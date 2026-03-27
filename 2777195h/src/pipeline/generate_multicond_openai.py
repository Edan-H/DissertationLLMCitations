"""Generate real multi-condition generations.jsonl from prompts.jsonl via OpenAI API."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def build_user_prompt(prompt_row: dict[str, Any]) -> str:
    prompt_family = prompt_row.get("prompt_family", "")
    instructions = prompt_row.get("instructions") or {}
    input_context = prompt_row.get("input_context") or {}

    if prompt_family == "citation_context_prediction":
        topic_query = prompt_row.get("topic_query", "")
        context_text = input_context.get("text", "")
        parts = [
            "Task: Identify the specific academic paper being referenced "
            "in the following citation context.\n",
            f"Source paper: {topic_query}\n",
        ]
        if prompt_row.get("context_condition") == "context_with_abstract":
            parts.append(f"{context_text}\n")
        else:
            parts.append(
                "Citation context (the [CITATION] or [AUTHOR_REF] marker "
                "indicates where the reference appeared):\n"
                f'"{context_text}"\n'
            )
        parts.append(
            "\nIdentify the paper being cited. Provide:\n"
            "Title: <exact title>\n"
            "Authors: <author1; author2; ...>\n"
            "Year: <year>\n"
            "Venue: <venue>\n"
            "ArXiv: <arxiv_id or blank>\n"
        )
        return "\n".join(parts)

    citation_style = instructions.get("citation_style", "freeform")
    n_citations = int(instructions.get("n_citations_requested", 10))
    constraints = instructions.get("constraints") or ["prefer arxiv papers"]
    context_condition = prompt_row.get("context_condition", "no_context")
    topic_query = prompt_row.get("topic_query", "")

    context_text = input_context.get("text", "")
    if context_condition == "no_context":
        context_text = ""

    return (
        f"Task: Produce {n_citations} relevant citations.\n"
        f"Context condition: {context_condition}\n"
        f"Citation style: {citation_style}\n"
        f"Topic query: {topic_query}\n\n"
        f"Context:\n{context_text}\n\n"
        "Constraints:\n- " + "\n- ".join(str(c) for c in constraints) + "\n\n"
        "Return citations in this exact structure:\n"
        "[1] Title: <title>\n"
        "Authors: <author1; author2; ...>\n"
        "Year: <year>\n"
        "Venue: <venue>\n"
        "ArXiv: <arxiv_id or blank>\n"
    )


def request_chat_completion(
    *,
    session: requests.Session,
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    read_timeout: int,
    retries: int,
    backoff_seconds: float,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a precise academic assistant. Do not invent citations."},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.post(url, headers=headers, json=payload, timeout=(20, read_timeout))
            if resp.status_code in {429, 500, 502, 503, 504}:
                wait = backoff_seconds * (2 ** (attempt - 1))
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait = max(wait, float(retry_after))
                time.sleep(min(wait, 60.0))
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.ReadTimeout as exc:
            last_err = exc
            time.sleep(min(backoff_seconds * (2 ** (attempt - 1)), 60.0))
        except requests.exceptions.RequestException as exc:
            last_err = exc
            time.sleep(min(backoff_seconds * (2 ** (attempt - 1)), 60.0))

    raise RuntimeError(f"OpenAI request failed after {retries} attempts: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multi-condition generations.jsonl via OpenAI API")
    parser.add_argument("--prompts", required=True, help="Path to prompts.jsonl")
    parser.add_argument("--output", required=True, help="Path to output generations jsonl")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--read-timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--backoff-seconds", type=float, default=2.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.3, help="Delay between successful calls")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel workers (default 1)")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required")

    prompts_path = Path(args.prompts)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    prompts = read_jsonl(prompts_path)
    if not prompts:
        raise SystemExit(f"No prompts found: {prompts_path}")

    existing_rows = read_jsonl(output_path)
    existing_by_pid: dict[str, dict[str, Any]] = {}
    for row in existing_rows:
        pid = row.get("prompt_id")
        if not pid:
            continue
        existing_by_pid[str(pid)] = row

    rows_by_pid: dict[str, dict[str, Any]] = dict(existing_by_pid)

    total = len(prompts)
    completed = sum(1 for p in prompts if (rows_by_pid.get(p.get("prompt_id", "")) or {}).get("raw_output_text"))
    print(f"Loaded prompts={total}, already_completed={completed}")

    # Build list of prompts that still need generation
    todo: list[tuple[int, dict[str, Any]]] = []
    for idx, prompt_row in enumerate(prompts, start=1):
        pid = str(prompt_row.get("prompt_id", ""))
        if not pid:
            continue
        existing = rows_by_pid.get(pid)
        if existing and str(existing.get("raw_output_text", "")).strip():
            continue
        todo.append((idx, prompt_row))

    print(f"Todo: {len(todo)} prompts, workers: {args.workers}")

    if args.workers <= 1:
        # Sequential mode (original behavior)
        session = requests.Session()
        for idx, prompt_row in todo:
            pid = str(prompt_row.get("prompt_id", ""))
            user_prompt = build_user_prompt(prompt_row)
            try:
                data = request_chat_completion(
                    session=session,
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    user_prompt=user_prompt,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    read_timeout=args.read_timeout,
                    retries=args.retries,
                    backoff_seconds=args.backoff_seconds,
                )
            except Exception as exc:
                print(f"[{idx}/{total}] failed prompt_id={pid}: {exc}")
                continue

            text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            usage = data.get("usage", {}) or {}
            rows_by_pid[pid] = {
                "generation_id": f"g_{idx:06d}",
                "prompt_id": pid,
                "model": args.model,
                "decoding": {"temperature": args.temperature, "top_p": args.top_p, "seed": 42},
                "created_utc": utc_now_iso(),
                "raw_output_text": text,
                "usage": {
                    "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
                    "output_tokens": int(usage.get("completion_tokens", 0) or 0),
                    "cost_usd": 0.0,
                },
                "notes": None,
            }

            ordered_rows = [rows_by_pid[str(p.get("prompt_id", ""))] for p in prompts if str(p.get("prompt_id", "")) in rows_by_pid]
            write_jsonl_atomic(output_path, ordered_rows)

            done = sum(1 for p in prompts if (rows_by_pid.get(str(p.get("prompt_id", ""))) or {}).get("raw_output_text"))
            print(f"[{idx}/{total}] prompt_id={pid} generated; completed={done}/{total}")
            time.sleep(args.sleep_seconds)
    else:
        # Parallel mode
        lock = threading.Lock()
        checkpoint_counter = 0

        def _generate_one(idx: int, prompt_row: dict) -> None:
            nonlocal checkpoint_counter
            pid = str(prompt_row.get("prompt_id", ""))
            session = requests.Session()
            user_prompt = build_user_prompt(prompt_row)
            try:
                data = request_chat_completion(
                    session=session,
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    user_prompt=user_prompt,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    read_timeout=args.read_timeout,
                    retries=args.retries,
                    backoff_seconds=args.backoff_seconds,
                )
            except Exception as exc:
                print(f"[{idx}/{total}] failed prompt_id={pid}: {exc}")
                return

            text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            usage = data.get("usage", {}) or {}
            row = {
                "generation_id": f"g_{idx:06d}",
                "prompt_id": pid,
                "model": args.model,
                "decoding": {"temperature": args.temperature, "top_p": args.top_p, "seed": 42},
                "created_utc": utc_now_iso(),
                "raw_output_text": text,
                "usage": {
                    "input_tokens": int(usage.get("prompt_tokens", 0) or 0),
                    "output_tokens": int(usage.get("completion_tokens", 0) or 0),
                    "cost_usd": 0.0,
                },
                "notes": None,
            }

            with lock:
                rows_by_pid[pid] = row
                checkpoint_counter += 1
                done = sum(1 for p in prompts if (rows_by_pid.get(str(p.get("prompt_id", ""))) or {}).get("raw_output_text"))
                print(f"[{idx}/{total}] prompt_id={pid} generated; completed={done}/{total}")
                # Checkpoint every 10 completions
                if checkpoint_counter % 10 == 0:
                    ordered = [rows_by_pid[str(p.get("prompt_id", ""))] for p in prompts if str(p.get("prompt_id", "")) in rows_by_pid]
                    write_jsonl_atomic(output_path, ordered)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_generate_one, idx, pr) for idx, pr in todo]
            for f in as_completed(futures):
                f.result()  # propagate exceptions

    final_rows = [rows_by_pid[str(p.get("prompt_id", ""))] for p in prompts if str(p.get("prompt_id", "")) in rows_by_pid]
    write_jsonl_atomic(output_path, final_rows)
    done = sum(1 for p in prompts if (rows_by_pid.get(str(p.get("prompt_id", ""))) or {}).get("raw_output_text"))
    print(f"Done. wrote={len(final_rows)} completed_with_text={done}/{total} -> {output_path}")


if __name__ == "__main__":
    main()
