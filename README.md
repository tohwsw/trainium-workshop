# Trainium workshop: native PyTorch, fine-tuning, and vLLM Neuron

One notebook, `trainium_workshop.ipynb`, with three labs. It runs on a single **trn2.3xlarge** using the **Deep Learning AMI Neuron (Ubuntu 26.04)** (the multi-framework DLAMI) on Neuron SDK 2.34.

| Lab | Topic | Model | NeuronCores |
|---|---|---|---|
| 1 | Native PyTorch (TorchNeuron): eager, autograd, `torch.compile`, static shapes, CPU-fallback checks | small MLPs | 1, interactive in the kernel |
| 2 | LoRA fine-tuning, data-parallel (4 replicas, hand-written gradient all-reduce); saved as a PEFT LoRA adapter; before/after eval with tensor parallelism and compiled `generate()`; merge for serving | Qwen3-8B | all 4 (`torchrun`) |
| 3 | Serving the fine-tuned model with vLLM Neuron at TP=4 (OpenAI API, streaming, batching, benchmark) | Qwen3-8B | all 4 |

Plan on about 2 hours with a cold compile cache.

## 1. Launch the instance

Use a capacity block, since trn2.3xlarge is often only available that way. Use a root volume of at least 500 GB.

```bash
aws ec2 run-instances \
  --region <region> \
  --instance-type trn2.3xlarge \
  --image-id resolve:ssm:/aws/service/neuron/dlami/multi-framework/ubuntu-26.04/latest/image_id \
  --key-name <key-pair> \
  --security-group-ids <sg-with-ssh> \
  --subnet-id <subnet-in-the-capacity-block-az> \
  --instance-market-options MarketType=capacity-block \
  --capacity-reservation-specification "CapacityReservationTarget={CapacityReservationId=<cr-id>}" \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":500,"VolumeType":"gp3","Iops":16000,"Throughput":1000}}]' \
  --metadata-options HttpTokens=required,HttpEndpoint=enabled \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=trainium-workshop}]' \
  --query 'Instances[0].InstanceId' --output text
```
The command prints the instance ID. Get the public IP once the instance is running:
```bash
aws ec2 describe-instances --region <region> --instance-ids <instance-id> \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text
```
The subnet needs a route to an internet gateway and must assign public IPs, so the instance can download the model and packages and you can SSH in. The security group needs inbound TCP 22 from your IP and must allow all outbound traffic. Port 8888 stays closed, because Jupyter is reached through the SSH tunnel in section 2.

## 2. Start JupyterLab on the instance
SSH to the instance, clone this repository to get the notebook, and activate the Python environment:
```bash
ssh -i <key>.pem ubuntu@<ip>
git clone https://github.com/tohwsw/trainium-workshop.git ~/trainium-workshop-repo
cd ~/trainium-workshop-repo
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
python -m ipykernel install --user --name torch-neuronx --display-name "Python (torch-neuronx)"
```
### Optional: Hugging Face token (recommended)
The notebook downloads Qwen3-8B from Hugging Face without logging in. Hugging Face rate-limits anonymous downloads from shared cloud IPs, so the download can fail with `429 Too Many Requests`. A free token avoids this. You can skip this step, and if the download fails later you can come back to it.

1. On your laptop, create a token at https://huggingface.co/settings/tokens. Choose **Create new token**, type **Read**, and copy it.
2. On the instance, in the same terminal where you ran the commands above, run:
   ```bash
   printf "HF token: "; read -rs HF_TOKEN; echo; export HF_TOKEN
   ```
3. The terminal shows `HF token:`. Paste your token and press Enter. Nothing appears as you paste, which is normal. To skip the token, press Enter without pasting.
4. Check that it is set, without printing it: `[ -n "$HF_TOKEN" ] && echo "token set" || echo "no token"`

The token exists only in this terminal session. It is never written to a file, and you shouldn't paste it into the notebook or commit it. Start JupyterLab from this same terminal, because the notebook's background download inherits the token from it.

If the download already failed with a 429, stop JupyterLab (Ctrl+C), run the `printf` line above, start JupyterLab again, and rerun cell 0.4 in the notebook. It restarts the failed download.

This Hugging Face token is separate from the `token=` value in the JupyterLab URL below, which is only the Jupyter login.
### Start JupyterLab
```bash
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
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
jupyter server list
```

Keep the token private. Anyone with it and a route to the port can run code on the instance.

In JupyterLab, open `trainium_workshop.ipynb`, select the **Python (torch-neuronx)** kernel, and run the cells from the top.

The notebook writes a few files next to itself: `workshop_common.py`, `setup_vllm_env.sh`, `lora_utils.py`, `evaluate_tp.py`, `train_lora_dp.py`, and `merge_adapter.py`. The repository's `.gitignore` ignores them, so they don't show up as changes in the clone.

The clone goes in `~/trainium-workshop-repo` because the notebook uses `~/trainium-workshop` for model weights, compile caches, and logs (see section 3). Keep the two apart so the checkout stays clean.

To pick up a newer version of the workshop later, run `git pull` in `~/trainium-workshop-repo`.

## 3. What the notebook does in the background

- Downloads `Qwen/Qwen3-8B` to `/opt/dlami/nvme/models` (local NVMe), or `~/trainium-workshop/models` if there's no NVMe. Set `WORKSHOP_MODEL_ROOT` to override.
- Finds a vLLM Neuron environment at `/opt/aws_neuronx_venv_pytorch_inference_vllm_*` (the multi-framework DLAMI has `/opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0`). If there isn't one, it builds `~/trainium-workshop/vllm-venv-v0.32.0.1.3.0` from the `vllm-project/vllm-neuron` release tag `v0.32.0.1.3.0` (vLLM 0.32.0).
- Keeps compile caches in `~/trainium-workshop/cache` (on EBS, so they survive a stop/start).
- Writes logs to `~/trainium-workshop/logs/`.

## 4. Pre-warming for a live session (recommended)

Cold compiles are the slowest part: Qwen3-8B `generate()` in Lab 2, and the vLLM server start in Lab 3. For a smooth customer session:

1. Run the whole notebook once on a template instance, with `WORKSHOP_MODEL_ROOT=~/trainium-workshop/models` exported before starting Jupyter. This keeps the weights on EBS, because NVMe isn't captured in an AMI.
2. Create an AMI from that instance and launch attendee instances from it. Models, the vLLM environment, and the NEFF and vLLM compile caches are all already in place.

Compile caches are keyed on the compiler version, LNC setting, and shapes. Don't change the bucket sizes, `PROMPT_LEN`, `SEQ_LEN`, or batch sizes between the dry run and the workshop.

## 5. Notes and limitations

- **Model support:** vLLM Neuron for SDK 2.34 lists Qwen3-32B as a validated Qwen3 text model. Its validated config needs 8 logical NeuronCores, which doesn't fit a trn2.3xlarge. This workshop serves Qwen3-8B, which has the same `Qwen3ForCausalLM` architecture and is the model the TorchNeuron Hugging Face inference tutorial validates.
- **LoRA adapter and serving:** Lab 2 saves the fine-tune as a LoRA adapter in the Hugging Face PEFT format (about 175 MB in `MODEL_ROOT/Qwen3-8B-anycompany-lora`), and 2.7 evaluates it by merging it into the tensor-parallel shards in memory. vLLM Neuron 0.32 serves LoRA adapters only for Llama models (Qwen3 fails at startup with `--enable-lora`), so 2.8 merges the adapter into a full checkpoint on the CPU for Lab 3.
- **Kernel restart after Lab 1:** a process keeps its NeuronCores until it exits, so the kernel restarts at the end of Lab 1. After that the kernel never imports `torch`, so the `torchrun` workers (Lab 2) and the vLLM server (Lab 3) can each take all 4 cores. If a Lab 2 or Lab 3 step fails with a device-busy error, check `neuron-top` for a leftover process, such as an unstopped vLLM server or a crashed `torchrun` worker. Background jobs record their state in `~/trainium-workshop/logs/*.pid` and `*.exit`, so they survive kernel restarts.
- **Lab 2 data parallelism:** each worker holds a full 16.4 GB replica on its 24 GB core. Only the LoRA gradients (~44M parameters) are all-reduced. PyTorch DDP isn't used because its startup sync would broadcast all 8B frozen base weights.
- **TorchNeuron is Beta** in SDK 2.34, so its APIs may change between releases. vLLM Neuron is GA as of 0.32.0.1.3.0.
- **LNC:** vLLM Neuron 0.32 defaults to LNC 1. Lab 3 sets `NEURON_LOGICAL_NC_CONFIG=2` so the server sees the same 4 logical cores as Labs 1 and 2.
- **Ubuntu 26.04 and Python 3.14:** the Ubuntu 26.04 DLAMI's virtual environments use Python 3.14. The packages that 0.3 installs (`transformers==5.19.0`, `accelerate==1.15.0`) have Python 3.14 wheels.

## 6. Clean up

Stop the vLLM server (Lab 3.9), then stop or terminate the instance.
