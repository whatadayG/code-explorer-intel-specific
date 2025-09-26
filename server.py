#!/usr/bin/env python3
"""
HTTP server for Code Explorer (Intel-specific): serves a static UI and exposes endpoints to read project JSONL results.
"""

import http.server
import socketserver
import os
import sys
import json
from urllib.parse import urlparse, parse_qs

# Absolute paths to the two JSONL files
OLD_SFT_JSONL = "/home/nickatomlin/georgiazhou/Inter-Intel/evaluation_results/old-sft-model-retesting-comparing/comparing_base_and_sfted_qwen_14b.jsonl"
NEW_SFT_JSONL = "/home/nickatomlin/georgiazhou/Inter-Intel/evaluation_results/new_sfted_qwen_14b_compare_base_results/comparing_base_and_sfted_qwen_14b.jsonl"
QWEN3_JSONL = "/home/nickatomlin/georgiazhou/Inter-Intel/evaluation_results/qwen3-8b-sfted/predictions.jsonl"

# Research question sources (search 1419 first, then 228)
RQ_FILE_1419 = "/home/nickatomlin/georgiazhou/Inter-Intel/datasets/BIG-reasoning-15-citation/missing_1419_research_questions.jsonl"
RQ_FILE_228 = "/home/nickatomlin/georgiazhou/Inter-Intel/datasets/BIG-reasoning-15-citation/overlap_228.jsonl"


def read_jsonl(path):
    records = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def stream_ids(path):
    ids = []
    i = 0
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                sid = obj.get('sample_id', i)
                ids.append(sid)
            except json.JSONDecodeError:
                ids.append(i)
            i += 1
    return ids


def get_item_by_index(path, idx):
    i = 0
    with open(path, 'r') as f:
        for line in f:
            if i == idx:
                return json.loads(line)
            i += 1
    return None


def parse_extracted_rq(value):
    if not value or not isinstance(value, str):
        return None
    try:
        obj = json.loads(value)
        if isinstance(obj, dict):
            return obj.get('research_question')
    except Exception:
        return None
    return None


def find_rq_in_jsonl(path, q):
    """Return (item, location) if research question q matches an entry in path.
    For 1419: match against extracted_research_question.research_question
    For 228: match against top-level research_question first, else extracted
    """
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Try top-level
            top = obj.get('research_question')
            if isinstance(top, str) and top.strip() == q.strip():
                return obj
            # Try extracted
            ext = parse_extracted_rq(obj.get('extracted_research_question'))
            if isinstance(ext, str) and ext.strip() == q.strip():
                return obj
    return None


class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        # More compact logging
        sys.stderr.write("%s - - [%s] %s\n" % (self.client_address[0], self.log_date_time_string(), format%args))

    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        # Data endpoints
        if path == '/data/old':
            return self._serve_jsonl_array(OLD_SFT_JSONL)
        if path == '/data/new':
            return self._serve_jsonl_array(NEW_SFT_JSONL)
        if path == '/data/qwen3':
            return self._serve_jsonl_array(QWEN3_JSONL)

        if path == '/data/old_ids':
            return self._serve_ids(OLD_SFT_JSONL)
        if path == '/data/new_ids':
            return self._serve_ids(NEW_SFT_JSONL)
        if path == '/data/qwen3_ids':
            return self._serve_ids(QWEN3_JSONL)

        if path == '/data/old/item':
            return self._serve_item_by_index(OLD_SFT_JSONL, qs)
        if path == '/data/new/item':
            return self._serve_item_by_index(NEW_SFT_JSONL, qs)
        if path == '/data/qwen3/item':
            return self._serve_item_by_index(QWEN3_JSONL, qs)

        # Research question lookup
        if path == '/rq/lookup':
            return self._serve_rq_lookup(qs)

        return super().do_GET()

    def _serve_json(self, obj, status=200):
        payload = json.dumps(obj).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except BrokenPipeError:
            pass
        except ConnectionResetError:
            pass

    def _serve_error(self, message, status=500):
        self._serve_json({"error": message}, status=status)

    def _serve_jsonl_array(self, path):
        try:
            data = read_jsonl(path)
            self._serve_json(data, status=200)
        except FileNotFoundError:
            self._serve_error('file not found', status=404)
        except Exception as e:
            self._serve_error(str(e), status=500)

    def _serve_ids(self, path):
        try:
            ids = stream_ids(path)
            self._serve_json(ids, status=200)
        except FileNotFoundError:
            self._serve_error('file not found', status=404)
        except Exception as e:
            self._serve_error(str(e), status=500)

    def _serve_item_by_index(self, path, qs):
        try:
            if 'index' not in qs:
                return self._serve_error('missing index query param', status=400)
            try:
                idx = int(qs['index'][0])
            except Exception:
                return self._serve_error('invalid index', status=400)
            item = get_item_by_index(path, idx)
            if item is None:
                return self._serve_error('index out of range', status=404)
            self._serve_json(item, status=200)
        except FileNotFoundError:
            self._serve_error('file not found', status=404)
        except Exception as e:
            self._serve_error(str(e), status=500)

    def _serve_rq_lookup(self, qs):
        try:
            if 'q' not in qs or not qs['q']:
                return self._serve_error('missing q query param', status=400)
            q = qs['q'][0]
            # Search 1419 first
            item = find_rq_in_jsonl(RQ_FILE_1419, q)
            found_in = 'missing_1419' if item is not None else None
            if item is None:
                item = find_rq_in_jsonl(RQ_FILE_228, q)
                found_in = 'overlap_228' if item is not None else None
            if item is None:
                return self._serve_json({"found": False})
            # Extract domains with fallback
            source_domain = item.get('source_domain') or item.get('domain_a')
            target_domain = item.get('target_domain') or item.get('domain_b')
            resp = {
                "found": True,
                "found_in": found_in,
                "source_domain": source_domain,
                "target_domain": target_domain,
                "item": item,
            }
            self._serve_json(resp, status=200)
        except FileNotFoundError:
            self._serve_error('file not found', status=404)
        except Exception as e:
            self._serve_error(str(e), status=500)


def main():
    port = 8000
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            print(f"Invalid port number: {sys.argv[1]}")
            sys.exit(1)

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    with socketserver.TCPServer(("", port), CustomHTTPRequestHandler) as httpd:
        print(f"Server running at http://localhost:{port}")
        print("Endpoints: /data/(old|new|qwen3)_ids, /data/(old|new|qwen3)/item?index=N, /data/(old|new|qwen3), /rq/lookup?q=... ")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            httpd.shutdown()


if __name__ == "__main__":
    main() 