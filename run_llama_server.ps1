param(
    [string]$ServerBin = $(if ($env:LLAMA_SERVER_BIN) { $env:LLAMA_SERVER_BIN } else { "llama-server" }),
    [string]$ModelPath = $(if ($env:ITHKUIL_GGUF_MODEL) { $env:ITHKUIL_GGUF_MODEL } else { ".\models\qwen2.5-1.5b-instruct-q4_k_m.gguf" }),
    [int]$Port = 8080,
    [int]$CtxSize = 4096
)

Write-Host "Starting llama-server on http://127.0.0.1:$Port with model $ModelPath ..."
& $ServerBin -m $ModelPath --host 127.0.0.1 --port $Port -c $CtxSize
