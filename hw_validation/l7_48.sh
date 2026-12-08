cd ~/maxtext-val
C="model_name=llama2-7b per_device_batch_size=1 max_target_length=2048 steps=20"
./run_train.sh l7_48_dot dot_product $C > l7_48_dot.log 2>&1
./run_train.sh l7_48_flash flash $C > l7_48_flash.log 2>&1
echo ALL_DONE
