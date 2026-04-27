"""Pinballbot entry point.

Platform-agnostic (Windows/Linux).
"""

import argparse
import cv2
import os

from image_recog import screen_capture
from player.env import PinballEnv


def parse_args():
    p = argparse.ArgumentParser(description="Run Pinballbot")
    p.add_argument("--exe-path", default=r"H:\\p\\pinball.exe",
                   help="Path to pinball.exe (Windows only)")
    p.add_argument("--title", default="Pinball",
                   help="Title search query for the game window (Windows/Linux)")
    p.add_argument("--mode", choices=["watch", "record", "play", "train"],
                   default="watch")
    p.add_argument("--tracker", choices=["classic", "nn"], default="classic")
    return p.parse_args()


def main():
    args = parse_args()

    # 1. Find Window (Platform-Agnostic)
    windows = []
    
    # Try EXE search on Windows
    if os.name == 'nt' and args.exe_path:
        windows = screen_capture.find_windows_by_exe(args.exe_path)
    
    # Fallback/Primary Title search
    if not windows:
        windows = screen_capture.find_windows_by_title(args.title)

    if not windows:
        print(f"No windows found matching '{args.title}' or EXE path.")
        return

    target_window = screen_capture.choose_window(windows)
    if target_window is None:
        print("No window chosen.")
        return

    # 2. Setup Environment
    env = PinballEnv(target_window, tracker=args.tracker)
    env.setup_debug_windows()

    # --- Mode setup ---
    recorder = None
    agent = None

    if args.mode == "record":
        from player.recorder import HumanRecorder
        recorder = HumanRecorder()
        print("\n=== RECORD MODE ===\n")

    elif args.mode in ("play", "train"):
        from player.ppo_agent import PinballAgent
        agent = PinballAgent(window=target_window, training=(args.mode == "train"))
        print(f"\n=== {args.mode.upper()} MODE ===\n")

    # --- Main loop ---
    obs = env.reset()
    try:
        while True:
            action = (False, False, False)
            extra_lines = []

            # Decision
            if args.mode == "record" and recorder:
                action = recorder.record_frame(obs.ball_stats, obs.game_w, obs.game_h, obs.diff)
            elif agent is not None:
                action = agent.act(obs)
                extra_lines = agent.get_overlay_lines()

            # Step
            next_obs, signals, _ = env.step(action)

            # Observe
            if agent is not None and args.mode == "train":
                agent.observe(signals, obs.game_phase)

            obs = next_obs

            # Watchdog & Render
            input_ctrl = agent.input if agent else None
            if env.handle_session_watchdog(input_ctrl):
                break

            env.render(obs, action, mode_label=args.mode.upper(), extra_lines=extra_lines)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if recorder: recorder.close()
        if agent:
            agent.save()
            agent.release()
        env.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
