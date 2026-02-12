"""Top-level runner for the screen capture and processing.

This script coordinates screen capture and image processing.

Modes:
    watch  — default, just tracks the ball visually
    record — activates human demonstration recording
    play   — loads a trained model and plays autonomously
    train  — PPO self-play training (plays + learns in real-time)
"""

import argparse
import time
import cv2
import numpy as np
from PIL import Image
from mss import mss

from image_recog import screen_capture
from image_recog import image_processing
from image_recog.ball_tracking import BallTracker
from player.game_state import GameState, GamePhase
from player.score_reader import ScoreReader


def main():
    parser = argparse.ArgumentParser(description="Run pinball screen capture and processing")
    parser.add_argument("--exe-path", required=False, default=r"H:\\p\\pinball.exe",
                        help="Full path to the target executable (e.g. H:\\p\\pinball.exe)")
    parser.add_argument("--mode", choices=["watch", "record", "play", "train"], default="watch",
                        help="watch|record|play|train")
    parser.add_argument("--tracker", choices=["classic", "nn"], default="classic",
                        help="Ball tracker: classic (Hough+template) or nn (YOLOv8 ONNX)")
    args = parser.parse_args()

    print(f"Looking for windows for executable: {args.exe_path}")
    windows = screen_capture.find_windows_by_exe(args.exe_path)
    if not windows:
        print("No windows found for that executable. Ensure the app is running and the path is correct.")
        return
    hwnd = screen_capture.choose_window(windows)
    if hwnd is None:
        print("No window chosen; exiting")
        return

    # ---- Mode setup ----
    recorder = None
    agent = None
    ppo_trainer = None
    score_reader = None
    ac_model = None
    train_input = None

    if args.mode == "record":
        from player.recorder import HumanRecorder
        recorder = HumanRecorder()
        print("\n=== RECORDING MODE ===")
        print("Play the game normally. Your inputs are being recorded.")
        print("Press Q in the OpenCV window to stop.\n")

    elif args.mode == "play":
        from player.agent import PinballAgent
        agent = PinballAgent(hwnd=hwnd)
        print("\n=== AI PLAY MODE ===")
        print("The agent is now controlling the game.")
        print("Press Q in the OpenCV window to stop.\n")

    elif args.mode == "train":
        import torch
        from player.model import ActorCritic
        from player.ppo import PPOTrainer
        from player.input_controller import InputController

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ac_model = ActorCritic().to(device)
        ppo_trainer = PPOTrainer(ac_model, device)

        # Try to resume from PPO checkpoint (BC weights incompatible with new architecture)
        if not ppo_trainer.load_checkpoint():
            print("[PPO] Starting fresh with multi-modal architecture")

        train_input = InputController(hwnd)

        print(f"\n=== PPO TRAINING MODE ({device}) ===")
        print("The agent will play and learn in real-time.")
        print("Press Q in the OpenCV window to stop.\n")

    else:
        print("\n=== WATCH MODE ===")
        print("Observing only. Use --mode record, play, or train.\n")

    # Shared state tracking
    score_reader = ScoreReader()
    game_state = GameState()

    print(f"Starting capture loop for hwnd={hwnd}")
    cv2.namedWindow("Full Capture + Debug", cv2.WINDOW_NORMAL)
    cv2.namedWindow("NN Input", cv2.WINDOW_NORMAL)
    cv2.namedWindow("UI Region", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Diff", cv2.WINDOW_NORMAL)
    
    # Position windows nicely if possible
    cv2.moveWindow("Full Capture + Debug", 0, 0)
    cv2.moveWindow("NN Input", 640, 0)
    cv2.moveWindow("UI Region", 1000, 0)
    cv2.moveWindow("Diff", 0, 500)

    if args.tracker == "nn":
        from image_recog.nn_ball_tracking import NNBallTracker
        tracker = NNBallTracker()
    else:
        tracker = BallTracker()
    
    TARGET_FPS = 60
    FRAME_TIME = 1.0 / TARGET_FPS

    restart_attempted_time = None

    try:
        with mss() as sct:
            while True:
                start_time = time.time()
                
                # 1. Capture
                left, top, width, height = screen_capture.grab_window_rect(hwnd)
                if width <= 0 or height <= 0:
                    time.sleep(0.1)
                    continue

                monitor = {"left": left, "top": top, "width": width, "height": height}
                sct_img = sct.grab(monitor)
                img = Image.frombytes("RGB", sct_img.size, sct_img.rgb)
                arr = np.array(img)
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

                # 2. Process
                # Isolate UI and Game
                game_region, ui_region, div_x = image_processing.isolate_ui_and_game(bgr)

                # Track ball and create isolated input
                isolated_ball_img, ball_stats, debug_info = tracker.update(game_region)

                # Get frame dimensions for preprocessing
                game_h, game_w = game_region.shape[:2]

                # ---- Mode-specific logic ----
                
                # Update Game State for all modes
                ui_state = score_reader.read_state(ui_region)
                prev_phase = game_state.phase
                game_state.update(ball_stats, ui_state, game_w, game_h)

                current_action = (0, 0, 0)
                agent_info = None
                train_stats = None

                if args.mode == "record" and recorder is not None:
                    diff_frame = debug_info.get("diff")
                    current_action = recorder.record_frame(ball_stats, game_w, game_h, diff_frame)
                    
                    # Display state in Record mode
                    cv2.putText(isolated_ball_img, f"State: {game_state.phase.name}", (10, 155),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

                elif args.mode == "play" and agent is not None:
                    agent_info = agent.act(ball_stats, game_w, game_h, ui_region)
                    current_action = (
                        agent_info["left"],
                        agent_info["right"],
                        agent_info["plunger"],
                    )

                elif args.mode == "train" and ppo_trainer is not None:
                    from player.model import preprocess_state, preprocess_diff
                    

                    
                    phase = game_state.phase
                    
                    state_vec = preprocess_state(ball_stats, game_w, game_h)
                    
                    # 2. Preprocess diff mask for CNN
                    raw_diff = debug_info.get("diff")
                    diff_processed = preprocess_diff(raw_diff)  # 84×84 float32

                    left = right = plunger = False
                    
                    # Store score for delta calculation
                    if not hasattr(game_state, "last_train_score"):
                        game_state.last_train_score = ui_state.score
                    
                    score_delta = max(0, ui_state.score - game_state.last_train_score)
                    
                    # REVISION: Suppress score rewards if ball is draining (anti-hacking)
                    if getattr(game_state, "suppress_score_rewards", False):
                        if score_delta > 0:
                            print(f"[REWARD] Suppressed score bonus +{score_delta} (drain zone)")
                        score_delta = 0

                    game_state.last_train_score = ui_state.score

                    # 3. Handle transitions and training
                    if phase == GamePhase.LAUNCHING:
                        # Penalty ONLY when we *transition* back to LAUNCHING (ball drained)
                        # This ignores the initial game start and dwelling in the plunger lane.
                        if prev_phase is not None and prev_phase != GamePhase.LAUNCHING:
                            if state_vec is not None:
                                ppo_trainer.store_transition(
                                    diff_processed, state_vec, np.zeros(3),
                                    ppo_trainer.BALL_LOST_PENALTY,
                                    0.0, 0.0, True)
                                print(f"[REWARD] Ball drained -> penalty {ppo_trainer.BALL_LOST_PENALTY}")

                    # NN acts in both LAUNCHING and PLAYING phases
                    if phase in (GamePhase.LAUNCHING, GamePhase.PLAYING) and state_vec is not None:
                         # NN decides ALL actions (including plunger)
                        diff_t = torch.tensor(diff_processed, device=device).unsqueeze(0).unsqueeze(0)  # [1,1,84,84]
                        state_t = torch.tensor(state_vec, device=device).unsqueeze(0)  # [1,7]
                        with torch.no_grad():
                            action, log_prob, _, value = ac_model.get_action_and_value(diff_t, state_t)
                        action_np = action.squeeze(0).cpu().numpy()
                        left = bool(action_np[0])
                        right = bool(action_np[1])
                        plunger = bool(action_np[2])

                        # Detect successful launch transition
                        launched = (prev_phase == GamePhase.LAUNCHING and phase == GamePhase.PLAYING)
                        if launched:
                            print("[REWARD] Launched! -> reward +{:.1f}".format(ppo_trainer.LAUNCH_REWARD))

                        reward = ppo_trainer.compute_reward(
                            score_delta, ball_lost=False, action=action_np, launched=launched,
                            is_launching=(phase == GamePhase.LAUNCHING))
                        
                        # Debug: log when score reward flows
                        if score_delta > 0:
                            print(f"[REWARD] Score +{score_delta} -> reward component +{score_delta * ppo_trainer.SCORE_REWARD_SCALE:.2f}")

                        ppo_trainer.store_transition(
                            diff_processed, state_vec, action_np, reward,
                            value.item(), log_prob.item(), False)

                        if ppo_trainer.ready():
                            train_stats = ppo_trainer.update()

                    elif phase == GamePhase.BALL_LOST:
                        pass  # No penalty here - wait for confirmed drain (LAUNCHING)

                    elif phase == GamePhase.GAME_OVER:
                        if game_state.should_restart:
                            train_input.restart_game()
                            game_state._restart()
                            game_state.last_train_score = 0 # Reset score tracking
                            score_reader.reset()

                    # --- Auto-Close / Auto-Restart Feature ---
                    # If BALL indicator is missing for too long, assume session is over/broken.
                    if ui_state.ball is not None and ui_state.ball > 0:
                        game_state.last_ball_seen_time = time.time()
                        # Ball is visible! If we were trying to restart, we succeeded.
                        if restart_attempted_time is not None:
                            print(f"\n[Auto-Restart] SUCCESS. Ball {ui_state.ball} detected. Resuming.")
                            restart_attempted_time = None
                        
                        # Logging for verification (throttled/inline to avoid spam if desired, but here we keep it)
                        print(f"\r[UI] Ball: {ui_state.ball}", end="", flush=True) 

                    else:
                        # Initialize if not set
                        if not hasattr(game_state, "last_ball_seen_time"):
                             game_state.last_ball_seen_time = time.time()
                        
                        no_ball_duration = time.time() - game_state.last_ball_seen_time
                        if no_ball_duration > 3.0:
                            # If we haven't tried restarting yet:
                            if restart_attempted_time is None:
                                if train_input is not None:
                                    print(f"\n[Auto-Restart] Ball missing for {no_ball_duration:.1f}s. Attempting restart (F2)...")
                                    train_input.restart_game()
                                    
                                    # Reset internal state to expect a new game
                                    game_state._restart()
                                    game_state.last_train_score = 0
                                    score_reader.reset()
                                    
                                    restart_attempted_time = time.time()
                                else:
                                    # Not in training/input mode -> just exit as before
                                    print(f"\n[Auto-Close] Ball indicator missing for {no_ball_duration:.1f}s. Ending session.")
                                    break
                            
                            else:
                                # We already tried restarting. Did it work?
                                # If we are here, it means we STILL don't see the ball.
                                time_since_restart = time.time() - restart_attempted_time
                                if time_since_restart > 5.0:
                                    print(f"\n[Auto-Restart] FAILED. No ball detected {time_since_restart:.1f}s after F2. High Score screen? Exiting.")
                                    break
                                else:
                                    print(f"\r[Auto-Restart] Waiting for ball... ({time_since_restart:.1f}s)", end="", flush=True)

                    train_input.apply_actions(left, right, plunger)
                    current_action = (left, right, plunger)
                

                # Add physics info to the isolated image display
                if ball_stats['pos']:
                    # Cleanly format position
                    pos_text = f"Pos: ({ball_stats['pos'][0]}, {ball_stats['pos'][1]})"
                    
                    cv2.putText(isolated_ball_img, pos_text, (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    cv2.putText(isolated_ball_img, f"Vel: ({ball_stats['velocity'][0]:.1f}, {ball_stats['velocity'][1]:.1f})", (10, 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                    cv2.putText(isolated_ball_img, f"Acc: ({ball_stats['acceleration'][0]:.1f}, {ball_stats['acceleration'][1]:.1f})", (10, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                # Always show confidence (even when ball not detected)
                conf = ball_stats.get('confidence', 0.0)
                conf_color = (0, 255, 0) if conf > 0.5 else (0, 255, 255) if conf > 0.3 else (0, 0, 255)
                cv2.putText(isolated_ball_img, f"Conf: {conf:.2f}", (10, 105),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, conf_color, 1)

                # Show current action state
                if args.mode == "record":
                    action_labels = ["L", "R", "P"]
                    action_text = " ".join(
                        f"[{label}]" if current_action[i] else f" {label} "
                        for i, label in enumerate(action_labels))
                    cv2.putText(isolated_ball_img, f"REC: {action_text}", (10, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

                elif args.mode == "play" and agent_info is not None:
                    # Show game phase
                    phase = agent_info["phase"]
                    phase_colors = {
                        "LAUNCHING": (255, 200, 0),
                        "PLAYING": (0, 255, 0),
                        "BALL_LOST": (0, 0, 255),
                        "GAME_OVER": (0, 0, 200),
                    }
                    phase_color = phase_colors.get(phase, (255, 255, 255))
                    cv2.putText(isolated_ball_img, f"State: {phase}", (10, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, phase_color, 2)

                    balls = agent_info["balls_used"]
                    cv2.putText(isolated_ball_img, f"Balls: {balls}/3", (10, 155),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                    # Action indicators
                    action_labels = ["L", "R", "P"]
                    action_text = " ".join(
                        f"[{label}]" if current_action[i] else f" {label} "
                        for i, label in enumerate(action_labels))
                    cv2.putText(isolated_ball_img, f"AI: {action_text}", (10, 180),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

                elif args.mode == "train" and ppo_trainer is not None:
                    phase_name = game_state.phase.name
                    phase_colors = {
                        "LAUNCHING": (255, 200, 0), "PLAYING": (0, 255, 0),
                        "BALL_LOST": (0, 0, 255), "GAME_OVER": (0, 0, 200),
                    }
                    cv2.putText(isolated_ball_img, f"TRAIN: {phase_name}", (10, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                phase_colors.get(phase_name, (255,255,255)), 2)
                    cv2.putText(isolated_ball_img,
                                f"Updates: {ppo_trainer.total_updates}", (10, 155),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    if ppo_trainer.episode_rewards:
                        avg_r = np.mean(ppo_trainer.episode_rewards[-5:])
                        cv2.putText(isolated_ball_img,
                                    f"Avg reward: {avg_r:.1f}", (10, 175),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 1)
                    # Action indicators
                    action_labels = ["L", "R", "P"]
                    action_text = " ".join(
                        f"[{label}]" if current_action[i] else f" {label} "
                        for i, label in enumerate(action_labels))
                    cv2.putText(isolated_ball_img, f"RL: {action_text}", (10, 200),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)


                # 3. Visuals
                # Draw the split line on the original
                debug_img = bgr.copy()
                cv2.line(debug_img, (div_x, 0), (div_x, height), (0, 0, 255), 2)
                cv2.putText(debug_img, f"Split X: {div_x}", (div_x + 5, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # Draw tracker-specific debug overlays
                if "search_rect" in debug_info:
                    sx1, sy1, sx2, sy2 = debug_info["search_rect"]
                    cv2.rectangle(debug_img, (sx1, sy1), (sx2, sy2), (0, 255, 0), 2)
                    cv2.putText(debug_img, "SEARCH", (sx1, sy1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                if "belief_rect" in debug_info:
                    bx1, by1, bx2, by2 = debug_info["belief_rect"]
                    cv2.rectangle(debug_img, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
                    cv2.putText(debug_img, "BELIEF", (bx1, by1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                if "detections" in debug_info:
                    # NN tracker: draw all YOLO detections
                    for det in debug_info["detections"]:
                        dx, dy = det["pos"]
                        dr = int(max(det["bbox_w"], det["bbox_h"]) / 2)
                        cv2.circle(debug_img, (dx, dy), dr, (0, 255, 0), 2)
                        cv2.putText(debug_img, f"{det['conf']:.2f}",
                                    (dx + dr + 3, dy), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.4, (0, 255, 0), 1)
                
                # Show results
                cv2.imshow("Full Capture + Debug", debug_img)
                cv2.imshow("NN Input", isolated_ball_img)
                cv2.imshow("UI Region", ui_region)
                
                if "diff" in debug_info:
                    cv2.imshow("Diff", debug_info["diff"])
                
                # Watch mode display
                if args.mode == "watch":
                    cv2.putText(isolated_ball_img, f"State: {game_state.phase.name}", (10, 155),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

                # Quit
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                # FPS Limit
                elapsed = time.time() - start_time
                if elapsed < FRAME_TIME:
                    time.sleep(FRAME_TIME - elapsed)
                    
    except KeyboardInterrupt:
        print("Stopped by user")
    finally:
        if recorder is not None:
            recorder.close()
        if agent is not None:
            agent.release_all()
        if ppo_trainer is not None:
            ppo_trainer.save_checkpoint()
            train_input.release_all()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
