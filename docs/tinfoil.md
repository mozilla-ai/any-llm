---
title: Private Inference with Tinfoil
description: Send requests that only an attested hardware enclave can read, directly or through a gateway
---

# Private Inference with Tinfoil

[Tinfoil](https://tinfoil.sh) runs open models inside hardware enclaves. The
`tinfoil` provider verifies an enclave before sending anything, then encrypts
each request body for it, so nothing between you and the enclave, Tinfoil's own
servers included, can read your prompts or the answers.

```bash
pip install 'any-llm-sdk[tinfoil]'
```

```python
from any_llm import AnyLLM

llm = AnyLLM.create("tinfoil")
response = llm.completion(
    model="gpt-oss-120b",
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

The key comes from `TINFOIL_API_KEY`. The first request that needs the enclave
blocks while it picks one of Tinfoil's routers and verifies it, and raises if the
verification fails. `AnyLLM.create` contacts nothing, and `list_models` reads the
model list Tinfoil publishes in the clear, so neither verifies an enclave.

## What the provider verifies

The provider uses Tinfoil's SDK, which checks three things before the first
request:

1. The enclave's hardware report is signed by AMD or Intel.
2. Its measurement matches the code Tinfoil published from
   [`tinfoilsh/confidential-model-router`](https://github.com/tinfoilsh/confidential-model-router),
   as recorded in [Sigstore](https://www.sigstore.dev).
3. The key it encrypts to is the one the signed report names.

Answers come back encrypted for you. The SDK verifies again when the enclave's
key changes.

## Through a gateway

Only the body is encrypted, so a gateway can authenticate, meter and forward a
request without reading it. Point `api_base` at the gateway:

```python
llm = AnyLLM.create(
    "tinfoil",
    api_key="<your-gateway-key>",
    api_base="https://gateway.example.com/v1/tinfoil/",
    attestation_bundle_url="https://atc.tinfoil.sh",
)
```

The verification still runs in your process, so the gateway is not trusted with
your content: a bundle that did not come from a genuine enclave fails wherever
it was fetched from.

The provider adds plaintext headers the gateway reads:

- `X-Tinfoil-Model`: the request's model, which the gateway can allow-list and
  price. The enclave refuses a request whose body names another model.
- `X-Tinfoil-Max-Output-Tokens`: your output limit, the smallest of
  `max_tokens`, `max_completion_tokens` and `max_output_tokens` you set. The
  enclave enforces this header in place of the limit in the body, so without
  it a gateway that sets its own would override yours.
- `X-Tinfoil-Enclave-Url`: the enclave the SDK verified, which the gateway sends
  the request to.

A model or output-limit header you set yourself is kept. `X-Tinfoil-Enclave-Url` is
SDK-managed: the SDK writes the enclave it verified, replacing one you supplied.
[Otari](https://docs.otari.ai) relays Tinfoil this way.

## Keep a record of the verification

`verification_document()` returns the SDK's record of its latest verification,
or `None` before the first request:
the enclave, the code release and measurement, the enclave's keys, each step's
outcome and when it ran.

```python
record = llm.verification_document()
print(record.enclave_host, record.release_digest, record.security_verified)
evidence = record.to_json()
```

`to_json()` serializes it. Keep it as evidence of which code served your requests, or compare it with what
a gateway recorded: one that verifies the enclave too names the same keys,
measurement and release. The SDK verifies again when the enclave's key changes,
so read the record again after a rotation. Keep the earlier records too: a later
one does not describe requests served under an earlier key.

## Options

These configure the verification. Every other option goes to the OpenAI client.

| Option | Default | What it does |
| --- | --- | --- |
| `enclave` | The host the bundle names, or one of Tinfoil's routers without `attestation_bundle_url` | The enclave to verify and use. |
| `repo` | `tinfoilsh/confidential-model-router` | The repository whose published code the enclave must match. |
| `measurement` | None | A measurement to pin instead of `repo`. Cannot be combined with `attestation_bundle_url`. |
| `attestation_bundle_url` | None | Where to fetch the attestation bundle, so the provider can verify without reaching the enclave directly. Must be `https`. |
| `transport` | `"ehbp"` | `"ehbp"` encrypts each body. `"tls"` pins the enclave's TLS certificate instead, which needs a direct connection, so it does not work through a gateway. |
| `user_cache_secret` | `TINFOIL_USER_CACHE_SECRET`, else one kept in `~/.tinfoil` | Scopes Tinfoil's prompt cache: requests with different secrets cannot observe each other's cache. It travels in the encrypted body. |

Passing `http_client` raises `UnsupportedParameterError`, since a different HTTP
client would send requests unverified.

## Supported features

Chat completions, with streaming, reasoning and images; the Responses API; and
embeddings. PDF input, `n` greater than one and moderation are not supported.
