cd ~/maxtext-val; while ! grep -q EDIT_RC setup.log; do sleep 10; done
grep -E 'PIP_RC|EDIT_RC' setup.log
. venv/bin/activate; cd maxtext
python -c 'import nkilib_src, nki; print(nkilib_src.__file__, nki.__version__)'
echo '=== backend test (JAX_PLATFORMS=cpu)'
JAX_PLATFORMS=cpu python3 -m pytest -q tests/unit/neuron_backend_test.py 2>&1 | tail -30
echo '=== flash test (JAX_PLATFORMS=cpu)'
JAX_PLATFORMS=cpu python3 -m pytest -q tests/unit/neuron_flash_attention_test.py 2>&1 | tail -60
echo UNIT_DONE
