# LLM Gateway

Turn your local Ollama models into a **sellable OpenAI-compatible API**. One Rust
binary, zero dependencies — it listens on `127.0.0.1:8787`, proxies
`/v1/chat/completions` to Ollama, meters usage per API key, and serves a small
dashboard.

Any OpenAI-compatible client (apps, agents, other people's code) can use it by
pointing `base_url` at your gateway and passing the API key you issue.

## Run it

```sh
cargo build --release
GATEWAY_ADMIN_SECRET=<pick-a-secret> ./target/release/llm-gateway
```

Config via env vars (all optional except the admin secret):

| Var | Default | Meaning |
|---|---|---|
| `GATEWAY_PORT` | `8787` | listen port |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | upstream Ollama |
| `GATEWAY_ADMIN_SECRET` | — | required for `/admin/*` |
| `PRICE_PER_1K_TOKENS` | `0.002` | your USD price per 1K tokens |
| `FREE_DAILY_TOKENS` | `100000` | free tier allowance (shown on dashboard) |

## API

```sh
# mint a key
curl -X POST http://127.0.0.1:8787/admin/keys -H "Authorization: Bearer $ADMIN"

# chat completions (OpenAI-compatible)
curl http://127.0.0.1:8787/v1/chat/completions \
  -H "Authorization: Bearer sk-gw-..." \
  -d '{"model":"robit/qwen4-35b-a3b-obliterated:latest","messages":[{"role":"user","content":"hi"}]}'

# list models
curl http://127.0.0.1:8787/v1/models

# usage per key (requests, tokens, cost_usd)
curl http://127.0.0.1:8787/admin/usage -H "Authorization: Bearer $ADMIN"
```

Keys and usage live in `~/.llm-gateway/keys.json` and `usage.json`.

## How the money actually works

The binary is the meter; **distribution is the product**. Three realistic routes,
fastest first:

1. **Sell keys directly** — you already have the audience problem, not the tech
   problem. Post the endpoint + a few sample keys with a free daily quota in
   communities where your niche hangs out (Discord servers for the models you
   run, Reddit, X). Charge via Stripe payment link or UPI/PayPal; hand out keys
   as they pay. Price against hosted alternatives: e.g. $1–3 per 1M tokens is
   undercutting commercial APIs while still paying for your electricity.
2. **List on RapidAPI** — they handle billing/keys/discovery; you point their
   gateway at a tunnel of this service (needs a public IP — `cloudflared tunnel`
   or Tailscale funnel makes that free). Their cut is ~20–30%, but demand comes
   to you.
3. **Bundle it with the Token Speed Monitor** — the mac app + this gateway as
   an "own your inference" kit: local-first developers pay for convenience, not
   tokens. Sell on Gumroad/LemonSqueezy as a downloadable pair.

Honest expectation: a single M1 Max running one 35B model serves a handful of
concurrent users comfortably (~20–40 tok/s each). That's enough for a small
paid group, not for a firehose. The moat isn't throughput — it's **private,
uncensored, fixed-price inference** for people who hate per-seat SaaS pricing.

## Known MVP limits

- No streaming (`stream:true` is not proxied yet — requests are forced to
  `stream:false`).
- No rate limiting / daily quota enforcement yet (usage is metered, not
  enforced).
- Single machine; no TLS (put it behind a tunnel for public exposure).