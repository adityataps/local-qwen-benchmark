"""Derive metrics from monotonic stream timestamps."""


def measure(events, ready_s, dispatch_s, terminal_s, usage, success):
    generated = [e["t"] for e in events if e["kind"] in ("content", "reasoning", "tool")]
    visible = [e["t"] for e in events if e["kind"] in ("content", "tool")]
    count = usage.get("completion_tokens")
    window = generated[-1] - generated[0] if len(generated) > 1 else 0
    return {
        "success": success,
        "client_queue_s": dispatch_s - ready_s,
        "ttft_generated_s": generated[0] - dispatch_s if generated else None,
        "ttft_visible_s": visible[0] - dispatch_s if visible else None,
        "ready_to_first_visible_s": visible[0] - ready_s if visible else None,
        "content_latency_s": generated[-1] - dispatch_s if generated else None,
        "ready_to_last_content_s": generated[-1] - ready_s if generated else None,
        "terminal_latency_s": terminal_s - dispatch_s,
        "ready_to_terminal_s": terminal_s - ready_s,
        "decode_tok_s": (count - 1) / window if success and count and count > 1 and window > 0 else None,
        "server_generation_tok_s": usage.get('generation_tokens_per_second') if success else None,
        "decode_rate_basis": "(usage completion_tokens - 1) / first-to-last generated chunk; approximate",
        "output_tokens": count,
        "input_tokens": usage.get("prompt_tokens"),
        "generated_chunks": len(generated),
        "max_chunk_gap_s": max((b-a for a,b in zip(generated, generated[1:])), default=None),
    }
