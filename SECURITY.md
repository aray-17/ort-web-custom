# Security Policy

## Reporting a vulnerability

Please email **research@anindaray.com** instead of filing a public GitHub issue. Include:

- a description of the issue and the affected component
- steps to reproduce
- any proof-of-concept code or model file, as small as possible

You can expect an acknowledgement within **7 days**. Please give the maintainer reasonable time to
investigate and prepare a fix before public disclosure.

## Scope

In scope:

- the WASM SIMD `MatMulNBits` kernel and the onnxruntime patch in `custom/`, for example an out-of-bounds
  read or write reached through a crafted model
- the prebuilt runtime in `vendor/ort-custom/`, where it differs from stock onnxruntime v1.30.0
- the engine, the converter and the workbench

Out of scope here, and best reported to the project concerned: issues in stock onnxruntime, in
`@huggingface/tokenizers`, or in the models themselves. `serve.py` is a local development server that
listens on localhost only and is not meant for deployment.
