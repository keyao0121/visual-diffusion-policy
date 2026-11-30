# Visual Diffusion Policy for Robot Manipulation

A reproduction of a visuomotor policy for the RoboMimic **NutAssemblySquare** task. A simulated Panda uses a tabletop camera, a wrist camera, and its proprioceptive state to place a square nut on its peg. The baseline and memory variants share two ResNet-18 encoders, a conditional 1-D U-Net and a DDPM action sampler. This repository extends [Diffusion Policy at commit 5ba07ac](https://github.com/real-stanford/diffusion_policy/tree/5ba07ac6661db573af695b419a7947ecb704690f). See the [upstream documentation](UPSTREAM.md) and [license](LICENSE).

## Temporal conditioning

Each observation contains two 84 × 84 RGB images, end-effector position and quaternion, and gripper position. The encoders produce a 1,033-dimensional feature per timestep. The baseline flattens the two most recent features. The memory variant first runs them through a causal, gated state-space recurrence with 128 hidden channels and a residual connection. The state starts at zero for each two-frame window. Both policies predict a 16-step trajectory and execute eight actions before observing again. Each action uses absolute position, a 6-D rotation representation and a gripper command.

[Memory implementation](diffusion_policy/model/memory/mamba_memory.py) · [Policy integration](diffusion_policy/policy/diffusion_unet_image_policy.py) · [Baseline configuration](diffusion_policy/config/square_visual_baseline.yaml) · [Memory configuration](diffusion_policy/config/square_visual_memory.yaml)

## Environment and data

Use the upstream Linux environment with MuJoCo 2.1, RoboMimic 0.2.0, the pinned Robosuite revision and offscreen rendering. The environment file pins the original PyTorch and diffusion scheduler versions. Install the MuJoCo native dependencies listed in the upstream README and extract the Linux MuJoCo 2.1 distribution before creating the environment. Set the path below to that installation. The legacy scheduler and W&B logger use older Hugging Face Hub and Sentry APIs.

```bash
export MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export MUJOCO_PY_MUJOCO_PATH="$MUJOCO_PATH"
export MUJOCO_PLUGIN_PATH="$MUJOCO_PATH/bin"
export LD_LIBRARY_PATH="$MUJOCO_PATH/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
conda env create -f conda_environment.yaml
conda activate robodiff
python -m pip install --no-deps huggingface-hub==0.25.2 sentry-sdk==1.45.1
python -m pip install -e .

dataset_dir=data/robomimic/datasets/square/ph
mkdir -p "$dataset_dir"
curl -fL --retry 3 -o "$dataset_dir/image.hdf5" \
  https://downloads.cs.stanford.edu/downloads/rt_benchmark/square/ph/image.hdf5
echo '8901b2e4546c59d57436e2dcad4ba643c806ae3db0133b4bd1859236a0f4eae0  '"$dataset_dir/image.hdf5" | sha256sum -c -
python diffusion_policy/scripts/robomimic_dataset_conversion.py \
  -i "$dataset_dir/image.hdf5" -o "$dataset_dir/image_abs.hdf5" -n 4
```

The original September–October run used this Stanford release and converted all 200 demonstrations with the pinned simulator. The converter restores the recorded simulator states and reads the OSC target pose for each demonstrated control. Preserve the input and output hashes with the run. Newer Square datasets can carry different simulator XML and controller definitions. [RoboMimic legacy dataset documentation](https://robomimic.github.io/docs/v0.2/datasets/robomimic_v0.1.html)

## Train and evaluate

Run from the repository root with a CUDA GPU and a working offscreen renderer. These commands train both variants sequentially. A new run directory keeps the resolved configuration, training logs, final weights and independent rollout scores together.

```bash
run=$(mktemp -d "$PWD/square-run.XXXXXXXX")
git rev-parse HEAD > "$run/revision.txt"
set -e
for model in baseline memory; do
  python train.py --config-name="square_visual_$model" hydra.run.dir="$run/$model"
  python eval.py --checkpoint "$run/$model/checkpoints/final.ckpt" \
    --output_dir "$run/${model}_evaluation" --device cuda:0 --inference-steps 100 --seed 42
done
```

Each run uses seed 42, 500 epochs, batch size 64 and EMA. Both final evaluations use 100 denoising steps, five test seeds (100000–100004) and a 400-step limit. The historical protocol used eight denoising steps in the baseline's periodic rollouts and 100 in the memory model's periodic rollouts. These settings affect action sampling. The training noise schedule has 100 timesteps in both cases. During training, the periodic `latest.ckpt` can predate the last optimizer update. The final evaluation above explicitly selects `final.ckpt`. The JSON includes each seed's maximum reward, the mean, the sampling configuration and the checkpoint epoch.

## CPU integration check

```bash
python -m reproduction.smoke data/robomimic/datasets/square/ph/image_abs.hdf5 smoke-result.json
```

This check takes two windows from the first demonstration, normalizes from that demonstration, and uses smaller U-Net widths. For each variant it runs three gradient updates and samples an eight-action chunk with 100 denoising steps. It also checks for a finite, nonzero gradient in the memory projection. Task success requires a separate closed-loop simulator evaluation.

## Closed-loop integration check on the legacy data

The measured Linux integration used Python 3.9, PyTorch 2.4.1+cu121, torchvision 0.19.1, diffusers 0.11.1, PyTorch3D 0.7.0, RoboMimic 0.2.0, the pinned Robosuite 1.2.0 revision and free-mujoco-py 2.1.6. Offscreen images were rendered through OSMesa.

Four full demonstrations from the Stanford file (523 transitions) were converted with the legacy OSC controller. Replaying the converted expert actions of demo_0 from its recorded simulator state produced a maximum reward of 1.0. Each learned policy received one optimizer update with a batch of four and U-Net widths 32/64/128. The evaluation loaded the final EMA checkpoint in a separate process and ran seed 100000 for 400 steps with 100 denoising steps. Both policies scored 0/1. This exercises the complete training and simulation path at a deliberately small training budget. [Training and rollout measurements](reproduction/legacy-closed-loop.json)

## Historical experiment

The original September–October terminal captures show a maximum reward of 1.0 on each of seeds 100000, 100001, 100002, 100003 and 100004 for each policy (5/5 per variant). The memory run’s October 5 training log reaches epoch 499 and global step 219999. The epoch of the evaluated periodic checkpoint cannot be established from these captures. Five successes per variant do not establish a performance advantage for memory. The [new CPU integration record](reproduction/cpu-smoke.json) contains the measured losses, memory gradient norms, action shapes and data hash. Both variants passed three gradient updates and 100-step sampling on the same two demonstration windows. The file for that offline check came from the [Robosuite 1.5.1 Square PH mirror](https://huggingface.co/datasets/ChaoyiPan/mip-dataset/blob/a5f797bfab3ded947014e63bae8a8c7a0c043951/robomimic/square/ph/image_abs.hdf5). Its controller and simulator metadata differ from the legacy training recipe above.
