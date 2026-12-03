Start the Virtual Environment

Run the ai server (using 1070)

$env:CUDA_VISIBLE_DEVICES="1"
.\llama-server.exe -m "C:\LocalAI\Models\Qwen3.5-9B-Q4_K_M.gguf" --jinja -c 32768 -ngl 99 -np 1 -fa on --port 8080

Dual gpu(4060 + 1070)
.\llama-server.exe -m "C:\LocalAI\Models\Qwen3.5-9B-Q4_K_M.gguf" -c 32768 -ngl 99 -np 1 -fa on -sm layer -ts 1,1

.\llama-server.exe -m "C:\LocalAI\Models\gpt-oss-20b-MXFP4.gguf" -c 16384 -ngl 99 -sm layer -ts 1/2 -fa on -b 512 -ub 128

Bench marking
.\llama-bench.exe -m "C:\LocalAI\Models\Qwen3.5-9B-Q4_K_M.gguf" -ngl 99 -fa 1 -p 512 -n 128 -d 0,4096,12288

.\llama-bench.exe -m "C:\LocalAI\Models\Qwen3.5-9B-Q4_K_M.gguf" -ngl 99 -sm layer -ts 1/1 -fa 0,1 -p 512 -n 128 -d 0,4096,12288

Server link
http://127.0.0.1:8080/