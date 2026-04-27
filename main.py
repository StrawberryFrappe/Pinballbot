"""Pinballbot entry point.

Modes:
    watch  — observe ball tracking only
    record — record human play
    play   — rule-based or BC agent plays
    train  — PPO agent trains in real-time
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
    p.add_argument("--tracker", choices=["classic", "nn"], default="classic",
                   help="Ball tracker backend")
    return p.parse_args()


def main():
    args = parse_args()

    windows = screen_capture.find_windows_by_exe(args.exe_path)
    if not windows:
        print("No windows found for that executable.")
        return

    hwnd = screen_capture.choose_window(windows)
    if hwnd is None:
        print("No window chosen — exiting.")
        return

    env = PinballEnv(hwnd, tracker=args.tracker)
    env.setup_debug_windows()

    # --- Mode setup ---
    recorder = agent = ppo_agent = input_ctrl = None

    if args.mode == "record":
        from player.recorder import HumanRecorder
        recorder = HumanRecorder()
        print("\n=== RECORDING MODE ===\nPress Q to stop.\n")

    elif args.mode == "play":
        from player.agent import PinballAgent
        agent = PinballAgent(hwnd=hwnd)
        print("\n=== PLAY MODE ===\nPress Q to stop.\n")

    elif args.mode == "train":
        from player.ppo_agent import PPOAgent
        ppo_agent = PPOAgent(hwnd=hwnd)
        input_ctrl = ppo_agent.input
        print(f"\n=== TRAIN MODE ({ppo_agent.device}) ===\nPress Q to stop.\n")

    else:
        print("\n=== WATCH MODE ===\n")

    # --- Main loop ---
    obs = env.reset()
    try:
        while True:
            action = (False, False, False)
            extra_lines = []

            if args.mode == "record" and recorder:
                diff = obs.diff
                action = recorder.record_frame(obs.ball_stats, obs.game_w, obs.game_h, diff)

            elif args.mode == "play" and agent:
                info = agent.act(obs.ball_stats, obs.game_w, obs.game_h, obs.ui_region)
                action = (info["left"], info["right"], info["plunger"])

            elif args.mode == "train" and ppo_agent:
                # Attach signals so PPOAgent can read them
                _, signals, _ = env.step(action)
                obs._signals = signals
                action = ppo_agent.act(obs)
                extra_lines = ppo_agent.get_train_stats()

            obs, signals, done = env.step(action)

            # Watchdog
            if env.handle_session_watchdog(input_ctrl):
                break

            # Render debug windows
            env.render(obs, action, mode_label=args.mode.upper(), extra_lines=extra_lines)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if recorder:
            recorder.close()
        if agent:
            agent.release_all()
        if ppo_agent:
            ppo_agent.save()
            ppo_agent.release()
        env.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
