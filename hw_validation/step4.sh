cd ~/maxtext-val
./run_train.sh tiny_flash flash base_emb_dim=512 base_num_query_heads=8 base_num_kv_heads=4 head_dim=64 base_mlp_dim=2048 base_num_decoder_layers=2 vocab_size=32000 per_device_batch_size=1 max_target_length=1024 steps=10 > tiny_flash.log 2>&1
cd maxtext && . ../venv/bin/activate && python3 ../device_flash_check.py > ../devcheck.log 2>&1; echo DEVCHECK_RC=$? >> ../devcheck.log
