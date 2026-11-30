Start the Virtual Environment
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
PS C:\LocalAI\Agents> .\.venv\Scripts\Activate.ps1


Run the ai server
.\llama-server.exe -m "C:\LocalAI\Models\qwen2.5-coder-7b-instruct-q4_k_m.gguf" -c 16384 -ngl 99 -np 1 -fa on --port 8080
.\llama-server.exe -m "C:\LocalAI\Models\Qwen3.5-9B-Q4_K_M.gguf" --jinja -c 32768 -ngl 99 -np 1 -fa on --port 8080

Bench marking
.\llama-bench.exe -m "C:\LocalAI\Models\qwen2.5-coder-7b-instruct-q4_k_m.gguf" -ngl 99 -fa 0,1 -ub 256,512,1024 -p 512,4096 -n 128
.\llama-bench.exe -m "C:\LocalAI\Models\Qwen3.5-9B-Q4_K_M.gguf" -ngl 99 -fa 1 -p 512 -n 128 -d 0,4096,12288

Server link
http://127.0.0.1:8080/