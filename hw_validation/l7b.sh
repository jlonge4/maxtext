cd ~/maxtext-val
./run_train.sh l7_bf16 dot_product model_name=llama2-7b per_device_batch_size=1 max_target_length=2048 steps=20 weight_dtype=bfloat16 > l7_bf16.log 2>&1
