set -x
cd ~/maxtext-val
/usr/local/bin/python3 -m venv --system-site-packages venv
. venv/bin/activate
pip list --format=freeze 2>/dev/null | grep -i -E "^(jax|jaxlib|jax.neuronx|libneuronxla|neuronx.cc|nki|ml.dtypes|numpy)==" > cons.txt
cat cons.txt
cd maxtext
pip install -c ../cons.txt -r src/dependencies/requirements/base_requirements/neuron-requirements.txt --extra-index-url https://pip.repos.neuron.amazonaws.com
echo PIP_RC=$?
pip install -e . --no-deps
echo EDIT_RC=$?
pip list 2>/dev/null | grep -i -E "^(jax|flax|optax|orbax|nki|neuronx|libneuronxla|tokamax|qwix|grain)"
