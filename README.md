# Trainium workshop: native PyTorch, fine-tuning, and vLLM Neuron

One notebook, `trainium_workshop.ipynb`, with three labs. It runs on a single **trn2.3xlarge** using the **Deep Learning AMI Neuron torch-neuronx 2.14.0 (Ubuntu 24.04)**, Neuron SDK 2.33.

| Lab | Topic | Model | NeuronCores |
|---|---|---|---|
| 1 | Native PyTorch (TorchNeuron): eager, autograd, `torch.compile`, static shapes, CPU-fallback checks | small MLPs | 1, interactive in the kernel |
| 2 | LoRA fine-tuning, data-parallel (4 replicas, hand-written gradient all-reduce); before/after eval with tensor parallelism and compiled `generate()`; merge | Qwen3-8B | all 4 (`torchrun`) |
| 3 | Serving the fine-tuned model with vLLM Neuron at TP=4 (OpenAI API, streaming, batching, benchmark) | Qwen3-8B | all 4 |

Plan on about 2 hours with a cold compile cache.

## 1. Launch the instance

Use a capacity block, since trn2.3xlarge is often only available that way. Use a root volume of at least 500 GB.

```bash
aws ec2 run-instances \
  --region <region> \
  --instance-type trn2.3xlarge \
  --image-id resolve:ssm:/aws/service/neuron/dlami/torch-neuronx-2.14.0/ubuntu-24.04/latest/image_id \
  --key-name <key-pair> \
  --security-group-ids <sg-with-ssh> \
  --subnet-id <subnet-in-the-capacity-block-az> \
  --instance-market-options MarketType=capacity-block \
  --capacity-reservation-specification "CapacityReservationTarget={CapacityReservationId=<cr-id>}" \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":500,"VolumeType":"gp3","Iops":16000,"Throughput":1000}}]' \
  --metadata-options HttpTokens=required,HttpEndpoint=enabled
```

## 2. Start JupyterLab on the instance

```bash
scp -i <key>.pem trainium_workshop.ipynb ubuntu@<ip>:~/
ssh -i <key>.pem ubuntu@<ip>

source /opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin/activate
pip install "jupyterlab==4.4.9" "ipykernel==6.30.1"
python -m ipykernel install --user --name torch-neuronx --display-name "Python (torch-neuronx)"
jupyter lab --no-browser --ip 127.0.0.1 --port 8888
```

When JupyterLab starts, it prints the URL to use. It includes a login token:

```text
    To access the server, open this file in a browser:
        file:///home/ubuntu/.local/share/jupyter/runtime/jpserver-<pid>-open.html
    Or copy and paste one of these URLs:
        http://127.0.0.1:8888/lab?token=<token>
```

Copy the `http://127.0.0.1:8888/lab?token=...` URL. Ignore the `file:///` link, because it only works in a browser running on the instance itself.

On your laptop, open an SSH tunnel and leave it running:

```bash
ssh -i <key>.pem -N -L 8888:localhost:8888 ubuntu@<ip>
```

Then paste the copied URL into your laptop's browser. The tunnel forwards `127.0.0.1:8888` on your laptop to Jupyter on the instance. If the login page asks for a password or token, paste the value after `token=`.

If the URL has scrolled away, print it again on the instance:

```bash
source /opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin/activate
jupyter server list
```

Keep the token private. Anyone with it and a route to the port can run code on the instance.

Select the **Python (torch-neuronx)** kernel and run the cells from the top.

The notebook writes a few files next to itself: `workshop_common.py`, `setup_vllm_env.sh`, `lora_utils.py`, `evaluate_tp.py`, and `train_lora_dp.py`. Start Jupyter from a writable directory, such as your home directory.

## 3. What the notebook does in the background

- Downloads `Qwen/Qwen3-8B` to `/opt/dlami/nvme/models` (local NVMe), or `~/trainium-workshop/models` if there's no NVMe. Set `WORKSHOP_MODEL_ROOT` to override.
- Finds a vLLM Neuron environment at `/opt/aws_neuronx_venv_pytorch_inference_vllm_*` (present on the multi-framework DLAMI). If there isn't one, it builds `~/trainium-workshop/vllm-venv` from `vllm-project/vllm-neuron` branch `release-0.29.0.1.2.0`.
- Keeps compile caches in `~/trainium-workshop/cache` (on EBS, so they survive a stop/start).
- Writes logs to `~/trainium-workshop/logs/`.

## 4. Pre-warming for a live session (recommended)

Cold compiles are the slowest part: Qwen3-8B `generate()` in Lab 2, and the vLLM server start in Lab 3. For a smooth customer session:

1. Run the whole notebook once on a template instance, with `WORKSHOP_MODEL_ROOT=~/trainium-workshop/models` exported before starting Jupyter. This keeps the weights on EBS, because NVMe isn't captured in an AMI.
2. Create an AMI from that instance and launch attendee instances from it. Models, the vLLM environment, and the NEFF and vLLM compile caches are all already in place.

Compile caches are keyed on the compiler version, LNC setting, and shapes. Don't change the bucket sizes, `PROMPT_LEN`, `SEQ_LEN`, or batch sizes between the dry run and the workshop.

## 5. Notes and limitations

- **Model support:** vLLM Neuron for SDK 2.33 lists Qwen3-32B as a validated Qwen3 text model. Its validated config needs 8 logical NeuronCores, which doesn't fit a trn2.3xlarge. This workshop serves Qwen3-8B, which has the same `Qwen3ForCausalLM` architecture and is the model the TorchNeuron Hugging Face inference tutorial validates.
- **LoRA serving:** vLLM Neuron doesn't support LoRA adapters yet, so Lab 2 merges the adapter into the base weights.
- **Kernel restart after Lab 1:** a process keeps its NeuronCores until it exits, so the kernel restarts at the end of Lab 1. After that the kernel never imports `torch`, so the `torchrun` workers (Lab 2) and the vLLM server (Lab 3) can each take all 4 cores. If a Lab 2 or Lab 3 step fails with a device-busy error, check `neuron-top` for a leftover process, such as an unstopped vLLM server or a crashed `torchrun` worker. Background jobs record their state in `~/trainium-workshop/logs/*.pid` and `*.exit`, so they survive kernel restarts.
- **Lab 2 data parallelism:** each worker holds a full 16.4 GB replica on its 24 GB core. Only the LoRA gradients (~44M parameters) are all-reduced. PyTorch DDP isn't used because its startup sync would broadcast all 8B frozen base weights.
- **TorchNeuron and vLLM Neuron are Beta** in SDK 2.33. APIs may change between releases.

## 6. Troubleshooting (issues found in the test run)

These are fixed in the notebook. They're listed here so you recognise them if an attendee runs an older copy.

| Symptom | Cause | Fix in the notebook |
|---|---|---|
| 2.4 or 2.6 fails with `... requires accelerate` | Transformers needs `accelerate` to load a model with `device_map` or `tp_plan` | 0.3 installs `accelerate==1.15.0` |
| vLLM server fails with `No EFA device found ...` | vLLM Neuron pins CPU threads near the EFA adapter; trn2.3xlarge has none, and a trn2.48xlarge launched without EFA interfaces has none either | 3.2 sets `NEURON_SKIP_EFA_AFFINITY=1` |
| vLLM server fails during compile with `posix_spawn failed: No such file or directory` | The Neuron compiler (`neuronx-cc`) is looked up on `PATH`, and the server isn't run from an activated venv | 3.2 and 3.7 put the vLLM venv's `bin` first on `PATH` |
| `NameError: name 'RESULTS_DIR' is not defined` (or another helper) | The kernel restarted, for example after Jupyter was restarted following a dropped SSH session | Rerun the first cell of Lab 2 ("After the restart, start here") and 2.1. 2.7 reloads the baseline answers from disk |

To find the real error when a `torchrun` step or the vLLM server fails, check `~/trainium-workshop/logs/`. The notebook only shows rank 0's console. Each worker's output is in `logs/<step>/`, and the server's is in `logs/vllm_server.log`.

Run Jupyter inside `tmux` so a dropped SSH connection doesn't take the kernel and any running job down with it.

**Known limitation:** the fine-tuned model is overfitted (final loss about 0.003 after 5 epochs on 30 examples). It answers single policy questions well, but a multi-part question such as the one in 3.4 can make it repeat "Happy trails!" until it hits `max_tokens` under greedy decoding, and it may mix up facts. Training for 2 epochs, adding mixed and general examples, or serving with Qwen's recommended sampling settings (`temperature=0.7, top_p=0.8, top_k=20`) would reduce this.

## 7. Clean up

Stop the vLLM server (Lab 3.9), then stop or terminate the instance.
