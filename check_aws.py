"""Preflight: confirm your AWS account can reach every model this project uses. Run this FIRST.

  python check_aws.py
"""
import traceback

import config


def check(name, fn):
    try:
        detail = fn()
        print(f"  OK    {name}  {detail or ''}")
        return True
    except Exception as e:
        print(f"  FAIL  {name}\n        {e.__class__.__name__}: {str(e)[:300]}")
        return False


def main():
    import boto3
    from aws_clients import claude, embed_one, rerank

    print(f"Region: {config.AWS_REGION}  (rerank region: {config.RERANK_REGION})")
    ok = check("AWS credentials", lambda: boto3.client("sts").get_caller_identity()["Arn"])
    ok &= check(f"Embeddings  {config.EMBED_MODEL}", lambda: f"dim={len(embed_one('test'))}")
    ok &= check(f"LLM         {config.CLAUDE_MODEL}",
                lambda: claude("Reply with the single word: ready", max_tokens=10).strip())
    ok &= check(f"LLM fast    {config.CLAUDE_FAST_MODEL}",
                lambda: claude("Reply with the single word: ready", model=config.CLAUDE_FAST_MODEL, max_tokens=10).strip())
    rr = check(f"Reranker    {config.RERANK_MODEL}",
               lambda: rerank("negligence", ["The duty of care was breached.", "The weather was sunny."], 1))
    print()
    if ok and rr:
        print("All good. Next: python fetch_data.py")
    elif ok:
        print("Core models OK. Reranker failed -- the pipeline will fall back to hybrid search.\n"
              "Fix: enable 'Amazon Rerank 1.0' in the Bedrock console (model access) for RERANK_REGION,\n"
              "or try RERANK_MODEL=cohere.rerank-v3-5:0.")
    else:
        print("Fix the FAIL lines above. Common causes:\n"
              " - model access not enabled: Bedrock console > Model access (enable Titan Embeddings V2 + Claude)\n"
              " - Sonnet 5.5 / Haiku 5.5 gated on your account: export CLAUDE_MODEL=anthropic.claude-sonnet-5\n"
              " - wrong region: export AWS_REGION=us-east-1 (or us-west-2)")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
