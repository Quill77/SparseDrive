#!/bin/bash
#SBATCH -o logs/setup_env.%j.log
#SBATCH --partition=titan
#SBATCH --qos=titan
#SBATCH -J setup_env
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1

set -euo pipefail

# nvidia-smi
# which nvcc || true


# sparsedrive_path="/lab/haoq_lab/12532563/SparseDrive"
# cd ${sparsedrive_path}

# # Install CUDA toolkit directly into the conda env and pin CUDA_HOME.
# source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
# conda activate sparsedrive

# # Clear potentially corrupted conda package cache before pulling CUDA packages.
# CONDA_PKGS_DIR="/lab/haoq_lab/12532563/.conda/pkgs"
# rm -f "${CONDA_PKGS_DIR}"/libcusparse-*.tar.bz2
# rm -f "${CONDA_PKGS_DIR}"/libcusparse-dev-*.tar.bz2
# conda clean -y --tarballs --packages >/dev/null 2>&1 || true

# # `ops` compilation needs more than nvcc/cudart headers; torch CUDA extensions
# # include headers such as `cusparse.h` and `cusolverDn.h`, so install the CUDA
# # dev libraries and explicitly pull in cuSPARSE/cuSOLVER runtime/dev packages.
# conda install -y -c "nvidia/label/cuda-11.6.0" \
#     cuda-nvcc \
#     cuda-cudart-dev \
#     cuda-libraries-dev \
#     libcusparse \
#     libcusparse-dev \
#     libcusolver \
#     libcusolver-dev

# export CUDA_HOME="/lab/haoq_lab/12532563/.conda/envs/sparsedrive"
# echo "Using fixed CUDA_HOME=${CUDA_HOME}"
# export PATH=${CUDA_HOME}/bin:${PATH}
# # conda 中装的 cuda toolkit 通常把库放在 $CUDA_HOME/lib（不一定有 lib64）
# export LD_LIBRARY_PATH=${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}
# # 让编译 CUDA/C++ 扩展时更容易找到头文件和库
# export CPATH=${CUDA_HOME}/include:${CPATH:-}
# export LIBRARY_PATH=${CUDA_HOME}/lib:${LIBRARY_PATH:-}

# python3 -m pip install --upgrade pip
# python3 -m pip install torch==1.13.0+cu116 torchvision==0.14.0+cu116 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu116
# python3 -m pip install mmcv-full==1.7.1 -f https://download.openmmlab.com/mmcv/dist/cu116/torch1.13/index.html
# python3 - <<'PY'
# from pathlib import Path
# src = Path("requirement.txt")
# dst = Path("requirement.no_mmcv.txt")
# lines = src.read_text().splitlines()
# dst.write_text(
#     "\n".join(
#         line for line in lines
#         if line.strip() and not line.strip().startswith("mmcv_full==")
#     ) + "\n"
# )
# PY
# python3 -m pip install -r requirement.no_mmcv.txt

# # Build C++/CUDA extensions needs a fast build backend.
# python3 -m pip install -q ninja

# # Compile the deformable_aggregation CUDA op (must run inside GPU slurm job).
# cd projects/mmdet3d_plugin/ops

# # CUDA 11.6 is sensitive to host compiler versions; switch to a compatible GCC.
# GCC_COMPAT_ROOT="/opt/ohpc/pub/compiler/gcc/9.4.0"
# export CC="${GCC_COMPAT_ROOT}/bin/gcc"
# export CXX="${GCC_COMPAT_ROOT}/bin/g++"
# export CUDAHOSTCXX="${CXX}"

# # Titan RTX compute capability is 7.5.
# # When running on login nodes (or when CUDA arch detection fails), torch may produce
# # empty arch list and crash; pin it explicitly.
# export FORCE_CUDA=1
# export TORCH_CUDA_ARCH_LIST="7.5"

# python3 setup.py develop
# cd ../../../

source /opt/ohpc/pub/apps/anaconda3/etc/profile.d/conda.sh
conda activate sparsedrive

export CUDA_HOME="${CONDA_PREFIX}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export CPATH="${CUDA_HOME}/include:${CPATH:-}"
export LIBRARY_PATH="${CUDA_HOME}/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib/python3.8/site-packages/torch/lib:${CUDA_HOME}/lib:${LD_LIBRARY_PATH:-}"

mkdir -p "${CONDA_PREFIX}/etc/conda/activate.d" "${CONDA_PREFIX}/etc/conda/deactivate.d"
cat > "${CONDA_PREFIX}/etc/conda/activate.d/sparsedrive_env.sh" <<EOF
#!/bin/bash
export CUDA_HOME="${CONDA_PREFIX}"
export PATH="\${CUDA_HOME}/bin:\${PATH}"
export CPATH="\${CUDA_HOME}/include:\${CPATH:-}"
export LIBRARY_PATH="\${CUDA_HOME}/lib:\${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib/python3.8/site-packages/torch/lib:\${CUDA_HOME}/lib:\${LD_LIBRARY_PATH:-}"
EOF

python -c "import deformable_aggregation_ext; print('ops ok')"