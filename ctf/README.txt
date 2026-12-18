Direct sbatch workflow (submit from this directory).
1. bash install_ctf_env.sh (network-enabled shell; separate environment includes scikit-learn).
2. Smoke test:
   J=$(sbatch --parsable --time=00:15:00 run_ctf_generate.sh --smoke-test); J=${J%%;*}
   sbatch --dependency=afterok:$J run_ctf_merge.sh --smoke-test
3. Full run:
   J=$(sbatch --parsable run_ctf_generate.sh); J=${J%%;*}
   M=$(sbatch --parsable --dependency=afterok:$J run_ctf_merge.sh); M=${M%%;*}
   sbatch --dependency=afterok:$M run_ctf_evaluate.sh  # optional
4. Edit ctf_settings.sh to change CTF_LAYERS; edit CTF_WORKERS and --array together. Do not change settings while jobs are queued/running. Keep workers fixed for cache reuse. Do not run overlapping submissions into same output. Cancel blocked merge/evaluation before resubmitting after a failure.
Default: 8 workers; 1,2,3 layers; 26208 samples/layer. CPU general partition, no GPU. 12 h time is a starting request; adjust based on measured runtime and cluster limits.
Each layer has exactly one uniformly random draw within each of 26 x 14 x 18 x 4 joint bins. The largest bank is generated first; merge saves nested smaller arrays. Validation/test independent (600 each), shared across sizes. Merge detects duplicate feature vectors and rejects them rather than silently dropping rows. No raw images stored. Preserve all output directories, including shards and banks, for reuse and symlink targets. Serial cache migration not automatic.
Output: KNN_CTF_Parallel_Results/datasets/N_26208, N_52416, N_78624. Smaller arrays saved separately, largest uses links to canonical arrays. Approx 11 GiB features plus overhead. Keep shards for future expansion. Smoke output is isolated under smoke_test.
