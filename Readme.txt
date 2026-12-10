Start the Virtual Environment

------- Current best runnable model (~27 t/s, on rtx 1070) ------
$env:CUDA_VISIBLE_DEVICES="1"

.\build\bin\llama-server.exe `
>>   -m "C:\LocalAI\models\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" `
>>   --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU `
>>   -ngl 99 --n-cpu-moe 34 `
>>   -c 65536 -ctk q8_0 -ctv q8_0 `
>>   --spec-type draft-mtp --spec-draft-n-max 2 `
>>   --jinja


.\llama-server.exe -m "C:\LocalAI\Models\Qwen3.5-9B-Q4_K_M.gguf" --jinja -c 32768 -ngl 99 -np 1 -fa on --port 8080

Dual gpu(4060 + 1070)
.\llama-server.exe -m "C:\LocalAI\Models\Qwen3.5-9B-Q4_K_M.gguf" -c 32768 -ngl 99 -np 1 -fa on -sm layer -ts 1,1

.\llama-server.exe -m "C:\LocalAI\Models\gpt-oss-20b-MXFP4.gguf" -c 16384 -ngl 99 -sm layer -ts 1/2 -fa on -b 512 -ub 128

Bench marking
.\llama-bench.exe -m "C:\LocalAI\Models\Qwen3.5-9B-Q4_K_M.gguf" -ngl 99 -fa 1 -p 512 -n 128 -d 0,4096,12288

.\llama-bench.exe -m "C:\LocalAI\Models\Qwen3.5-9B-Q4_K_M.gguf" -ngl 99 -sm layer -ts 1/1 -fa 0,1 -p 512 -n 128 -d 0,4096,12288

Server link
http://127.0.0.1:8080/