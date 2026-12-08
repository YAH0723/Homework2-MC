source /root/miniconda3_baselines/etc/profile.d/conda.sh
conda activate mc_baselines
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export LP_NUM_THREADS=2
export BASELINES_REPO=/root/projects/Homework2-MC-baselines
