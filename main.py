"""Pinballbot entry point.

Follows a strict Perception -> Decision -> Action -> Observation loop.
"""

import argparse
import cv2

from image_recog import screen_capture
from player.env import PinballEnv


def parse_args():
    p = argparse.ArgumentParser(description="Run Pinballbot")
    p.add_argument("--exe-path", default=r"H:\\p\\pinball.exe",
                   help="Path to pinball.exe")
    p.add_argument("--mode", choices=["watch", "record", "play", "train"],
                   default="watch")
    p.add_argument("--tracker", choices=["classic", "nn"], default="classic")
    return p.parse_args()


def main():
    args = parse_args()

    windows = screen_capture.find_windows_by_exe(args.exe_path)
    if not windows:
        print("No windows found.")
        return

    hwnd = screen_capture.choose_window(windows)
    if hwnd is None:
        print("No window chosen.")
        return

    env = PinballEnv(hwnd, tracker=args.tracker)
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
        agent = PinballAgent(hwnd=hwnd, training=(args.mode == "train"))
        print(f"\n=== {args.mode.upper()} MODE ===\n")

    # --- Main loop ---
    obs = env.reset()
    try:
        while True:
            action = (False, False, False)
            extra_lines = []

            # 1. Decision (Action Choice)
            if args.mode == "record" and recorder:
                action = recorder.record_frame(obs.ball_stats, obs.game_w, obs.game_h, obs.diff)
            elif agent is not None:
                action = agent.act(obs)
                extra_lines = agent.get_overlay_lines()

            # 2. Action (Environment Step)
            # This is now the ONLY call to env.step(), preventing the 'Reward Thief' bug.
            next_obs, signals, _ = env.step(action)

            # 3. Observation (Learning)
            if agent is not None and args.mode == "train":
                agent.observe(signals, obs.game_phase)

            # Update current observation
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
