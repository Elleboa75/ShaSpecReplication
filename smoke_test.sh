#!/bin/bash
#SBATCH --job-name=shaspec_smoke_test         		# Job name
#SBATCH --partition=gpu                		# Partition name (cpu or gpu)
#SBATCH --cpus-per-task=4              		# Number of CPU cores per task
#SBATCH --gres=gpu:1                   		# Number of GPUs per node, remove this for cpu only
#SBATCH --time=00:15:00                		# Time limit of the job in HH:MM:SS
#SBATCH --mem=48G                    		# Total memory per node
#SBATCH --output=/hpc/uu_inf_aidsaitfl/d_vanghelescu/ShaSpec/output/slurm_%j.log      	# Directory of your output log

set -euo pipefail

# Start interactive bash session



# Activate your own conda environment (replace mmp with your env name)
source /hpc/uu_inf_aidsaitfl/miniforge3/etc/profile.d/conda.sh
conda activate /hpc/uu_inf_aidsaitfl/d_vanghelescu/envs/ShaSpec

# cd to your own directory
cd /hpc/uu_inf_aidsaitfl/d_vanghelescu/ShaSpec/
mkdir -p logs snapshots/smoke_test

# Sanity Check
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"


# Run your file(s)
python -u train_SS.py \
--snapshot_dir=snapshots/smoke_test/ \
--input_size=80,160,160 \
--batch_size=1 \
--num_gpus=1 \
--num_steps=2 \
--val_pred_every=2000 \
--learning_rate=1e-2 \
--num_classes=3 \
--num_workers=4 \
--train_list=BraTS18/BraTS18_train_all.csv \
--val_list=BraTS18/BraTS18_val.csv \
--random_mirror=True \
--random_scale=True \
--weight_std=True \
--train_only \
--reload_path=snapshots/tmp/final.pth \
--reload_from_checkpoint=False
