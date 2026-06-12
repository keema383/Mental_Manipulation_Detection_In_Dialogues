import argparse
import os
import subprocess
import sys
import time

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CODE_DIR)


def run_script(name):
    script = os.path.join(CODE_DIR, f"{name}.py")
    subprocess.run([sys.executable, script], cwd=PROJECT_DIR, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce all capstone experiments end-to-end."
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Skip all training steps and run only mega_eval, eval_cocodistill, "
             "generate_figures, and generate_report.",
    )
    args = parser.parse_args()

    start_time = time.time()

    if not args.eval_only:
        print("Step 1/11: Running baselines (tournament)...")
        run_script("run_baselines")

        print("Step 2/11: Running SFT — Qwen2.5-7B...")
        run_script("run_sft")

        print("Step 3/11: Running SFT — Gemma-2-9B...")
        run_script("run_sft_gemma")

        print("Step 4/11: Running DPO — Qwen2.5-7B...")
        run_script("run_dpo")

        print("Step 5/11: Running DPO — Gemma-2-9B...")
        run_script("run_dpo_gemma")

        print("Step 6/11: Running DPO — Qwen2.5-7B + COCODistill...")
        run_script("run_dpo_qwen_cocodistill")

        print("Step 7/11: Running DPO — Gemma-2-9B + COCODistill...")
        run_script("run_dpo_gemma_cocodistill")

        print("Step 8/11: Running mega evaluation...")
        run_script("mega_eval")

        print("Step 9/11: Running COCODistill evaluation...")
        run_script("eval_cocodistill")

        print("Step 10/11: Generating figures...")
        run_script("generate_figures")

        print("Step 11/11: Generating report...")
        run_script("generate_report")

    else:
        print("--eval_only mode: skipping all training steps.\n")

        print("Step 1/4: Running mega evaluation...")
        run_script("mega_eval")

        print("Step 2/4: Running COCODistill evaluation...")
        run_script("eval_cocodistill")

        print("Step 3/4: Generating figures...")
        run_script("generate_figures")

        print("Step 4/4: Generating report...")
        run_script("generate_report")

    elapsed = time.time() - start_time
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\nAll steps complete. Total elapsed time: {hours}h {minutes}m {seconds}s")


if __name__ == "__main__":
    main()
