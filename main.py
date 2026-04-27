"""Pinballbot entry point.

Modes:
    watch  — observe ball tracking only (no agent)
    record — record human play for behavioral cloning pre-training
    play   — inference-only agent (ActorCritic from PPO checkpoint)
    train  — live PPO training (ActorCritic updates in real-time)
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
                   help="Ball tracker: classic (Hough) or nn (YOLOv8)")
    return p.parse_args()


def main():
    args = parse_args()

    windows = screen_capture.find_windows_by_exe(args.exe_path)
    if not windows:
        print("No windows found. Is the game running?")
        return

    hwnd = screen_capture.choose_window(windows)
    if hwnd is None:
        print("No window chosen — exiting.")
        return

    env = PinballEnv(hwnd, tracker=args.tracker)
    env.setup_debug_windows()

    # --- Mode setup ---
    recorder = None
    agent = None

    if args.mode == "record":
        from player.recorder import HumanRecorder
        recorder = HumanRecorder()
        print("\n=== RECORD MODE — Press Q to stop. ===\n")

    elif args.mode == "play":
        from player.ppo_agent import PinballAgent
        agent = PinballAgent(hwnd=hwnd, training=False)
        print("\n=== PLAY MODE — Press Q to stop. ===\n")

    elif args.mode == "train":
        from player.ppo_agent import PinballAgent
        agent = PinballAgent(hwnd=hwnd, training=True)
        print(f"\n=== TRAIN MODE ({agent.device}) — Press Q to stop. ===\n")

    else:
        print("\n=== WATCH MODE ===\n")

    # --- Main loop ---
    obs = env.reset()
    try:
        while True:
            action = (False, False, False)
            extra_lines = []

            if args.mode == "record" and recorder:
                action = recorder.record_frame(obs.ball_stats, obs.game_w, obs.game_h, obs.diff)

            elif agent is not None:
                # Compute reward signals and attach to obs for the agent
                _, signals, _ = env._compute_signals(obs)
                obs._signals = signals
                action = agent.act(obs)
                extra_lines = agent.get_overlay_lines()

            obs, _, _ = env.step(action)

            # Watchdog: auto-restart if ball disappears too long
            input_ctrl = agent.input if agent else None
            if env.handle_session_watchdog(input_ctrl):
                break

            env.render(obs, action, mode_label=args.mode.upper(),
                       extra_lines=extra_lines)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if recorder:
            recorder.close()
        if agent:
            agent.save()
            agent.release()
        env.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
