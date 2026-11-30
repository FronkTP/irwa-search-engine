import json
import re
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from search_engine import preprocess_text


# Constants for session, mission, and dwell-time management

PHYSICAL_SESSION_TIMEOUT_SEC = 30 * 60   # 30 minutes inactivity ends a physical session
MISSION_TIMEOUT_SEC = 10 * 60            # 10 minutes gap starts a new logical mission
MAX_VALID_DWELL_TIME_SEC = 30 * 60       # Cap dwell time at 30 mins to avoid abandoned-tab skew


# User-agent parsing regex patterns for browser, OS, and device detection

def parse_user_agent(ua_string):
    """Extract browser, OS, and device type from User-Agent header."""
    ua = ua_string or ""
    ua_lower = ua.lower()

    # Browser detection (order matters because Edge/Chrome share tokens)
    if "edg/" in ua_lower or "edge/" in ua_lower:
        browser = "Edge"
    elif "opr/" in ua_lower or "opera" in ua_lower:
        browser = "Opera"
    elif "chrome/" in ua_lower and "chromium" not in ua_lower:
        browser = "Chrome"
    elif "firefox/" in ua_lower:
        browser = "Firefox"
    elif "safari/" in ua_lower and "chrome/" not in ua_lower:
        browser = "Safari"
    else:
        browser = "Other"

    # OS detection
    if "windows" in ua_lower:
        os_name = "Windows"
    elif "iphone" in ua_lower or "ipad" in ua_lower or "ios" in ua_lower:
        os_name = "iOS"
    elif "mac os x" in ua_lower or "macintosh" in ua_lower:
        os_name = "macOS"
    elif "android" in ua_lower:
        os_name = "Android"
    elif "linux" in ua_lower:
        os_name = "Linux"
    else:
        os_name = "Other"

    # Device type
    if any(k in ua_lower for k in ("mobile", "iphone", "android")):
        device = "Mobile"
    elif any(k in ua_lower for k in ("ipad", "tablet")):
        device = "Tablet"
    else:
        device = "Desktop"

    return browser, os_name, device


def resolve_geo_from_ip(ip_address):
    """
    Lightweight IP-to-location resolver.
    Maps local/private IPs cleanly for local Flask evaluation without external API failures.
    """
    if not ip_address:
        return "Unknown", "Unknown"
    if ip_address in ("127.0.0.1", "::1") or ip_address.startswith(("192.168.", "10.", "172.")):
        return "Barcelona (Local)", "Spain"
    return "External Network", "Unknown"


# Star Schema Analytics Score

class WebAnalyticsEngine:
    """
    In-memory Star Schema store for Search Engine Web Analytics.
    Dimension tables: dim_sessions, dim_missions, dim_queries, dim_documents
    Fact tables:      fact_requests, fact_clicks
    """

    def __init__(self):
        self.dim_sessions = {}      # session_id -> dict
        self.dim_missions = {}      # mission_id -> dict
        self.dim_queries = {}       # query_id -> dict
        self.dim_documents = {}     # pid -> dict

        self.fact_requests = []     # list of request dicts
        self.fact_clicks = []       # list of click dicts

        # Tracks active state per browser cookie ID
        self._browser_state = {}

    def _now(self):
        return datetime.now(timezone.utc)

    def get_or_create_session(self, browser_token, ip_address, user_agent):
        """
        Manage physical sessions (30-min inactivity window) and visitor context.
        """
        now = self._now()
        now_ts = now.timestamp()
        state = self._browser_state.get(browser_token)

        if state is None or (now_ts - state["last_active_ts"]) > PHYSICAL_SESSION_TIMEOUT_SEC:
            session_id = f"sess_{uuid.uuid4().hex[:10]}"
            browser, os_name, device = parse_user_agent(user_agent)
            city, country = resolve_geo_from_ip(ip_address)

            self.dim_sessions[session_id] = {
                "session_id": session_id,
                "ip_address": ip_address or "127.0.0.1",
                "browser": browser,
                "os": os_name,
                "device_type": device,
                "city": city,
                "country": country,
                "started_at": now.isoformat(),
                "last_active_at": now.isoformat(),
                "hour_of_day": now.hour,
                "date": now.strftime("%Y-%m-%d"),
                "request_count": 0,
                "query_count": 0,
                "click_count": 0,
            }

            state = {
                "session_id": session_id,
                "last_active_ts": now_ts,
                "active_mission_id": None,
                "last_query_terms": set(),
                "last_query_ts": 0.0,
                "last_query_id": None,
                "last_ranking_method": "custom",
                "pending_click_id": None,
                "pending_click_ts": None,
            }
            self._browser_state[browser_token] = state
        else:
            session_id = state["session_id"]
            state["last_active_ts"] = now_ts
            self.dim_sessions[session_id]["last_active_at"] = now.isoformat()

        return session_id, state

    def finalize_pending_dwell_time(self, browser_token):
        """
        Compute dwell time when a user returns to /search or / from a product details page.
        """
        state = self._browser_state.get(browser_token)
        if not state or not state.get("pending_click_id"):
            return

        now_ts = self._now().timestamp()
        elapsed = round(now_ts - state["pending_click_ts"], 2)

        if 0 <= elapsed <= MAX_VALID_DWELL_TIME_SEC:
            click_id = state["pending_click_id"]
            for click in reversed(self.fact_clicks):
                if click["click_id"] == click_id:
                    click["dwell_time_sec"] = elapsed
                    break

        state["pending_click_id"] = None
        state["pending_click_ts"] = None

    def log_request(self, browser_token, ip_address, user_agent, endpoint, method, path, status_code, response_time_ms):
        """Record an entry in fact_requests and update session counters."""
        session_id, state = self.get_or_create_session(browser_token, ip_address, user_agent)
        now = self._now()

        req_record = {
            "request_id": f"req_{uuid.uuid4().hex[:10]}",
            "session_id": session_id,
            "mission_id": state.get("active_mission_id"),
            "query_id": state.get("last_query_id"),
            "timestamp": now.isoformat(),
            "hour": now.hour,
            "date": now.strftime("%Y-%m-%d"),
            "endpoint": endpoint or "unknown",
            "path": path,
            "method": method,
            "status_code": status_code,
            "response_time_ms": round(response_time_ms, 2),
        }
        self.fact_requests.append(req_record)
        self.dim_sessions[session_id]["request_count"] += 1
        return req_record

    def log_search(self, browser_token, ip_address, user_agent, raw_query, ranking_method, results_count):
        """
        Record a search query in dim_queries and group related queries into logical missions (dim_missions).
        """
        self.finalize_pending_dwell_time(browser_token)
        session_id, state = self.get_or_create_session(browser_token, ip_address, user_agent)

        now = self._now()
        now_ts = now.timestamp()
        terms = preprocess_text(raw_query)
        term_set = set(terms)

        # Determine logical mission continuity (shared preprocessed terms & < 10 min gap)
        prev_terms = state.get("last_query_terms", set())
        time_since_last_q = now_ts - state.get("last_query_ts", 0.0)
        shared_terms = term_set.intersection(prev_terms)

        if (
            state.get("active_mission_id") is None
            or time_since_last_q > MISSION_TIMEOUT_SEC
            or (prev_terms and term_set and len(shared_terms) == 0)
        ):
            mission_id = f"miss_{uuid.uuid4().hex[:8]}"
            self.dim_missions[mission_id] = {
                "mission_id": mission_id,
                "session_id": session_id,
                "started_at": now.isoformat(),
                "queries": [],
                "topic_terms": list(term_set),
                "click_count": 0,
            }
            state["active_mission_id"] = mission_id
        else:
            mission_id = state["active_mission_id"]
            existing_terms = set(self.dim_missions[mission_id]["topic_terms"])
            self.dim_missions[mission_id]["topic_terms"] = list(existing_terms.union(term_set))

        query_id = f"qry_{uuid.uuid4().hex[:10]}"
        self.dim_queries[query_id] = {
            "query_id": query_id,
            "session_id": session_id,
            "mission_id": mission_id,
            "raw_query": raw_query.strip(),
            "normalized_query": " ".join(terms),
            "terms": terms,
            "term_count": len(terms),
            "ranking_method": ranking_method,
            "results_count": results_count,
            "executed_at": now.isoformat(),
        }

        self.dim_missions[mission_id]["queries"].append(raw_query.strip())
        self.dim_sessions[session_id]["query_count"] += 1

        state["last_query_terms"] = term_set
        state["last_query_ts"] = now_ts
        state["last_query_id"] = query_id
        state["last_ranking_method"] = ranking_method

        return query_id, mission_id

    def log_click(self, browser_token, ip_address, user_agent, product, rank_position=None, query_id=None, ranking_method=None):
        """
        Record a product click in fact_clicks, store product metadata in dim_documents,
        and start the dwell-time timer.
        """
        session_id, state = self.get_or_create_session(browser_token, ip_address, user_agent)
        now = self._now()
        pid = str(product["pid"])

        # Cache product details in dim_documents
        if pid not in self.dim_documents:
            self.dim_documents[pid] = {
                "pid": pid,
                "title": product.get("title", "Unknown Product"),
                "description": product.get("description", ""),
                "brand": product.get("brand") or "Unknown",
                "category": product.get("category") or "Unknown",
                "selling_price": product.get("selling_price_num"),
            }

        effective_query_id = query_id or state.get("last_query_id")
        effective_method = ranking_method or state.get("last_ranking_method", "custom")
        mission_id = state.get("active_mission_id")

        query_text = (
            self.dim_queries[effective_query_id]["raw_query"]
            if effective_query_id in self.dim_queries
            else "(direct visit)"
        )

        click_id = f"clk_{uuid.uuid4().hex[:10]}"
        click_record = {
            "click_id": click_id,
            "session_id": session_id,
            "mission_id": mission_id,
            "query_id": effective_query_id,
            "query_text": query_text,
            "pid": pid,
            "rank_position": int(rank_position) if rank_position is not None else None,
            "ranking_method": effective_method,
            "clicked_at": now.isoformat(),
            "dwell_time_sec": None,  # Populated when user returns to search results
        }
        self.fact_clicks.append(click_record)
        self.dim_sessions[session_id]["click_count"] += 1

        if mission_id and mission_id in self.dim_missions:
            self.dim_missions[mission_id]["click_count"] += 1

        # Start dwell-time tracking for this click
        state["pending_click_id"] = click_id
        state["pending_click_ts"] = now.timestamp()

        return click_id

    # Reporting and aggregation queries for /stats & /dashboard
    
    def get_clicked_docs_stats(self):
        """Format clicked document aggregates for stats.html."""
        counts = Counter(c["pid"] for c in self.fact_clicks)
        dwell_by_pid = {}
        ranks_by_pid = {}

        for c in self.fact_clicks:
            pid = c["pid"]
            if c["dwell_time_sec"] is not None:
                dwell_by_pid.setdefault(pid, []).append(c["dwell_time_sec"])
            if c["rank_position"] is not None:
                ranks_by_pid.setdefault(pid, []).append(c["rank_position"])

        stats_list = []
        for pid, count in counts.most_common():
            doc = self.dim_documents.get(pid, {})
            dwells = dwell_by_pid.get(pid, [])
            ranks = ranks_by_pid.get(pid, [])
            stats_list.append({
                "pid": pid,
                "count": count,
                "title": doc.get("title", pid),
                "description": doc.get("description", ""),
                "brand": doc.get("brand", "Unknown"),
                "avg_dwell_time": round(sum(dwells) / len(dwells), 1) if dwells else None,
                "avg_rank": round(sum(ranks) / len(ranks), 1) if ranks else None,
            })
        return stats_list

    def get_dashboard_metrics(self):
        """Compute all KPIs and chart datasets for dashboard.html."""
        total_requests = len(self.fact_requests)
        total_sessions = len(self.dim_sessions)
        total_missions = len(self.dim_missions)
        total_queries = len(self.dim_queries)
        total_clicks = len(self.fact_clicks)

        # Click-Through Rate (CTR): % of searches that led to at least one click
        clicked_query_ids = {c["query_id"] for c in self.fact_clicks if c["query_id"]}
        ctr = round((len(clicked_query_ids) / total_queries) * 100, 1) if total_queries else 0.0

        # Zero-result search rate
        zero_result_queries = sum(1 for q in self.dim_queries.values() if q["results_count"] == 0)
        zero_result_rate = round((zero_result_queries / total_queries) * 100, 1) if total_queries else 0.0

        # Average dwell time across clicks where user returned
        valid_dwells = [c["dwell_time_sec"] for c in self.fact_clicks if c["dwell_time_sec"] is not None]
        avg_dwell_time = round(sum(valid_dwells) / len(valid_dwells), 1) if valid_dwells else 0.0

        # Average query length (number of preprocessed terms)
        term_counts = [q["term_count"] for q in self.dim_queries.values()]
        avg_query_terms = round(sum(term_counts) / len(term_counts), 2) if term_counts else 0.0

        # Top queries
        query_counter = Counter(q["raw_query"].lower() for q in self.dim_queries.values())
        top_queries = query_counter.most_common(8)

        # Top searched terms
        term_counter = Counter(t for q in self.dim_queries.values() for t in q["terms"])
        top_terms = term_counter.most_common(10)

        # Ranking method usage & CTR by method
        method_queries = Counter(q["ranking_method"] for q in self.dim_queries.values())
        method_clicks = Counter(c["ranking_method"] for c in self.fact_clicks)

        # Click rank distribution (positions 1..20)
        rank_counter = Counter(c["rank_position"] for c in self.fact_clicks if c["rank_position"] is not None)
        sorted_ranks = sorted(rank_counter.items())

        # Visitor context breakdowns
        browser_counts = Counter(s["browser"] for s in self.dim_sessions.values())
        os_counts = Counter(s["os"] for s in self.dim_sessions.values())
        device_counts = Counter(s["device_type"] for s in self.dim_sessions.values())
        city_counts = Counter(f"{s['city']}, {s['country']}" for s in self.dim_sessions.values())

        # Hourly traffic distribution (0-23)
        hourly_counts = Counter(r["hour"] for r in self.fact_requests)
        hours_labels = [f"{h:02d}:00" for h in range(24)]
        hours_values = [hourly_counts.get(h, 0) for h in range(24)]

        # Top clicked documents
        top_docs = self.get_clicked_docs_stats()[:8]

        return {
            "kpis": {
                "total_requests": total_requests,
                "total_sessions": total_sessions,
                "total_missions": total_missions,
                "total_queries": total_queries,
                "total_clicks": total_clicks,
                "ctr": ctr,
                "zero_result_rate": zero_result_rate,
                "avg_dwell_time": avg_dwell_time,
                "avg_query_terms": avg_query_terms,
            },
            "charts": {
                "top_docs_labels": [d["title"][:28] + ("..." if len(d["title"]) > 28 else "") for d in top_docs],
                "top_docs_values": [d["count"] for d in top_docs],
                "top_queries_labels": [q for q, _ in top_queries],
                "top_queries_values": [c for _, c in top_queries],
                "top_terms_labels": [t for t, _ in top_terms],
                "top_terms_values": [c for _, c in top_terms],
                "rank_labels": [f"Rank #{r}" for r, _ in sorted_ranks],
                "rank_values": [c for _, c in sorted_ranks],
                "browser_labels": list(browser_counts.keys()),
                "browser_values": list(browser_counts.values()),
                "os_labels": list(os_counts.keys()),
                "os_values": list(os_counts.values()),
                "device_labels": list(device_counts.keys()),
                "device_values": list(device_counts.values()),
                "city_labels": list(city_counts.keys()),
                "city_values": list(city_counts.values()),
                "method_labels": list(method_queries.keys()),
                "method_query_values": [method_queries[m] for m in method_queries],
                "method_click_values": [method_clicks.get(m, 0) for m in method_queries],
                "hours_labels": hours_labels,
                "hours_values": hours_values,
            },
            "recent_sessions": list(reversed(list(self.dim_sessions.values())))[:10],
            "recent_missions": list(reversed(list(self.dim_missions.values())))[:10],
            "recent_clicks": list(reversed(self.fact_clicks))[:15],
        }


# Singleton instance imported by app.py
analytics_store = WebAnalyticsEngine()