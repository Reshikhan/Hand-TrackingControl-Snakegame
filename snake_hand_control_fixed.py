"""Hand-controlled Snake using MediaPipe, OpenCV and Pygame.

Compact single-file implementation:
- Palm-center movement controls the snake.
- EMA smoothing with boost bypass.
- Fist detection (distance + angle) pauses tracking.
- Slider + keyboard controls for speed.
- Persistence to hand_config.json for tuning.
"""

import os
import json
import time
import math
import threading
import sys
from collections import deque

import cv2
import mediapipe as mp
import pygame


class HandTracker(threading.Thread):
    def __init__(self, src=0, show_cam=True, smoothing=0.25, min_magnitude=0.02,
                 boost_threshold=0.08, fold_threshold=0.28, fist_count_required=4):
        super().__init__(daemon=True)
        self.src = src
        self.show_cam = show_cam
        self.cap = cv2.VideoCapture(self.src)
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp_draw = mp.solutions.drawing_utils

        self.lock = threading.Lock()
        self.direction = None
        self.running = True

        self.smoothing = float(smoothing)
        self.avg_dx = 0.0
        self.avg_dy = 0.0
        self.min_magnitude = float(min_magnitude)
        self.boost_threshold = float(boost_threshold)
        self._calibrating = False

        self.last_palm = None

        self.fist = False
        self.fold_threshold = float(fold_threshold)
        self.fist_count_required = int(fist_count_required)
        self.angle_cos_threshold = 0.3

        self.config_path = os.path.join(os.path.dirname(__file__), 'hand_config.json')
        self._load_config()

    def _load_config(self):
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                with self.lock:
                    if 'fold_threshold' in data:
                        self.fold_threshold = float(data['fold_threshold'])
                    if 'fist_count_required' in data:
                        self.fist_count_required = int(data['fist_count_required'])
                    if 'angle_cos_threshold' in data:
                        self.angle_cos_threshold = float(data['angle_cos_threshold'])
                    if 'smoothing' in data:
                        self.smoothing = float(data['smoothing'])
            except Exception:
                pass

    def save_config(self):
        data = {
            'fold_threshold': float(self.fold_threshold),
            'fist_count_required': int(self.fist_count_required),
            'angle_cos_threshold': float(self.angle_cos_threshold),
            'smoothing': float(self.smoothing),
        }
        try:
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.hands.process(rgb)

            new_dir = None
            if res.multi_hand_landmarks:
                hand = res.multi_hand_landmarks[0]
                px = (hand.landmark[0].x + hand.landmark[5].x + hand.landmark[9].x +
                      hand.landmark[13].x + hand.landmark[17].x) / 5.0
                py = (hand.landmark[0].y + hand.landmark[5].y + hand.landmark[9].y +
                      hand.landmark[13].y + hand.landmark[17].y) / 5.0

                if self.last_palm is None:
                    raw_dx = raw_dy = 0.0
                else:
                    raw_dx = px - self.last_palm[0]
                    raw_dy = py - self.last_palm[1]
                self.last_palm = (px, py)

                wrist = hand.landmark[0]
                mid_mcp = hand.landmark[9]
                hand_size = math.hypot(wrist.x - mid_mcp.x, wrist.y - mid_mcp.y) + 1e-9
                tips = [4, 8, 12, 16, 20]
                pip_idx = {4: 3, 8: 6, 12: 10, 16: 14, 20: 18}
                mcp_idx = {4: 2, 8: 5, 12: 9, 16: 13, 20: 17}
                fist_count = 0
                for t in tips:
                    tip = hand.landmark[t]
                    d = math.hypot(tip.x - px, tip.y - py)
                    nd = d / hand_size
                    folded_by_distance = nd < self.fold_threshold

                    pip = hand.landmark[pip_idx[t]]
                    mcp = hand.landmark[mcp_idx[t]]
                    v1x = tip.x - pip.x
                    v1y = tip.y - pip.y
                    v2x = mcp.x - pip.x
                    v2y = mcp.y - pip.y
                    denom = (math.hypot(v1x, v1y) * math.hypot(v2x, v2y)) + 1e-9
                    cosang = (v1x * v2x + v1y * v2y) / denom
                    folded_by_angle = cosang < self.angle_cos_threshold

                    if folded_by_distance or folded_by_angle:
                        fist_count += 1

                with self.lock:
                    self.fist = fist_count >= self.fist_count_required

                if self.fist:
                    self.avg_dx = self.avg_dy = 0.0
                    mag = 0.0
                else:
                    raw_mag = math.hypot(raw_dx, raw_dy)
                    if raw_mag >= self.boost_threshold:
                        self.avg_dx = raw_dx
                        self.avg_dy = raw_dy
                    else:
                        a = self.smoothing
                        self.avg_dx = a * raw_dx + (1 - a) * self.avg_dx
                        self.avg_dy = a * raw_dy + (1 - a) * self.avg_dy
                    mag = math.hypot(self.avg_dx, self.avg_dy)

                if self._calibrating:
                    self.min_magnitude = max(self.min_magnitude, mag * 1.2)

                if mag < self.min_magnitude:
                    new_dir = None
                else:
                    nx = self.avg_dx / mag
                    ny = self.avg_dy / mag
                    diag_thresh = 0.35
                    if abs(nx) > diag_thresh and abs(ny) > diag_thresh:
                        if ny < 0 and nx > 0:
                            new_dir = 'UP_RIGHT'
                        elif ny < 0 and nx < 0:
                            new_dir = 'UP_LEFT'
                        elif ny > 0 and nx > 0:
                            new_dir = 'DOWN_RIGHT'
                        else:
                            new_dir = 'DOWN_LEFT'
                    else:
                        if abs(self.avg_dx) > abs(self.avg_dy):
                            new_dir = 'RIGHT' if self.avg_dx > 0 else 'LEFT'
                        else:
                            new_dir = 'DOWN' if self.avg_dy > 0 else 'UP'

                if self.show_cam:
                    self.mp_draw.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)
                    x1, y1 = int(self.last_palm[0] * w), int(self.last_palm[1] * h)
                    x2, y2 = int(px * w), int(py * h)
                    cv2.arrowedLine(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            with self.lock:
                if new_dir is not None:
                    self.direction = new_dir

            if self.show_cam:
                cv2.imshow('Hand Tracker', frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    self.running = False

        self.cap.release()
        if self.show_cam:
            cv2.destroyAllWindows()

    def get_direction(self):
        with self.lock:
            return self.direction

    def stop(self):
        self.running = False

    def calibrate(self, seconds=2.0):
        self._calibrating = True
        t_end = time.time() + seconds
        mags = []
        while time.time() < t_end and self.running:
            with self.lock:
                mag = math.hypot(self.avg_dx, self.avg_dy)
            mags.append(mag)
            time.sleep(0.05)
        if mags:
            baseline = sum(mags) / len(mags)
            with self.lock:
                self.min_magnitude = max(0.01, baseline * 1.5)
        self._calibrating = False


class SnakeGame:
    def __init__(self, grid_size=20, cell_size=20, speed=4, hand_tracker=None):
        pygame.init()
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.width = grid_size * cell_size
        self.height = grid_size * cell_size
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption('Hand-Controlled Snake')
        self.clock = pygame.time.Clock()
        self.speed = int(speed)
        self.hand_tracker = hand_tracker

        self.reset()
        self.paused = False
        self.calibrating = False

        self.slider_rect = pygame.Rect(8, self.height - 28, self.width - 16, 16)
        self.knob_x = self._speed_to_knob(self.speed)
        self.dragging = False

    def _speed_to_knob(self, speed):
        t = (speed - 1) / (20 - 1)
        return int(self.slider_rect.x + t * (self.slider_rect.w))

    def _knob_to_speed(self, x):
        t = (x - self.slider_rect.x) / max(1, self.slider_rect.w)
        s = round(1 + t * (20 - 1))
        return max(1, min(20, s))

    def reset(self):
        mid = self.grid_size // 2
        self.snake = deque([(mid, mid), (mid - 1, mid), (mid - 2, mid)])
        self.dir = (1, 0)
        self.spawn_food()
        self.score = 0
        self.game_over = False

    def spawn_food(self):
        import random
        while True:
            fx = random.randrange(0, self.grid_size)
            fy = random.randrange(0, self.grid_size)
            if (fx, fy) not in self.snake:
                self.food = (fx, fy)
                return

    def handle_hand_direction(self):
        if not self.hand_tracker:
            return
        if getattr(self.hand_tracker, 'fist', False):
            return
        hd = self.hand_tracker.get_direction()
        if hd is None:
            return
        mapping = {
            'UP': (0, -1), 'DOWN': (0, 1), 'LEFT': (-1, 0), 'RIGHT': (1, 0),
            'UP_RIGHT': (1, -1), 'UP_LEFT': (-1, -1), 'DOWN_RIGHT': (1, 1), 'DOWN_LEFT': (-1, 1),
        }
        new_dir = mapping.get(hd)
        if new_dir and (new_dir[0] != -self.dir[0] or new_dir[1] != -self.dir[1]):
            self.dir = new_dir

    def handle_keyboard(self, event):
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        if key == pygame.K_p:
            self.paused = not self.paused
            return
        if key == pygame.K_c and self.hand_tracker:
            if not getattr(self.hand_tracker, '_calibrating', False):
                t = threading.Thread(target=self.hand_tracker.calibrate, args=(2.0,), daemon=True)
                t.start()
            return
        if key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.speed = max(1, self.speed - 1)
            self.knob_x = self._speed_to_knob(self.speed)
            return
        if key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.speed = min(20, self.speed + 1)
            self.knob_x = self._speed_to_knob(self.speed)
            return
        if key == pygame.K_LEFTBRACKET and self.hand_tracker:
            ht = self.hand_tracker
            with ht.lock:
                ht.fold_threshold = max(0.08, ht.fold_threshold - 0.02)
                ht.save_config()
            return
        if key == pygame.K_RIGHTBRACKET and self.hand_tracker:
            ht = self.hand_tracker
            with ht.lock:
                ht.fold_threshold = min(0.6, ht.fold_threshold + 0.02)
                ht.save_config()
            return
        if key == pygame.K_f and self.hand_tracker:
            ht = self.hand_tracker
            with ht.lock:
                if ht.fist_count_required <= 3:
                    ht.fist_count_required = 4
                elif ht.fist_count_required == 4:
                    ht.fist_count_required = 5
                else:
                    ht.fist_count_required = 3
                ht.save_config()
            return
        if key in (pygame.K_UP, pygame.K_w):
            if self.dir != (0, 1):
                self.dir = (0, -1)
        elif key in (pygame.K_DOWN, pygame.K_s):
            if self.dir != (0, -1):
                self.dir = (0, 1)
        elif key in (pygame.K_LEFT, pygame.K_a):
            if self.dir != (1, 0):
                self.dir = (-1, 0)
        elif key in (pygame.K_RIGHT, pygame.K_d):
            if self.dir != (-1, 0):
                self.dir = (1, 0)
        elif key == pygame.K_r and self.game_over:
            self.reset()

    def step(self):
        if self.game_over or self.paused:
            return
        head = self.snake[0]
        nx = (head[0] + self.dir[0]) % self.grid_size
        ny = (head[1] + self.dir[1]) % self.grid_size
        new_head = (nx, ny)
        if new_head in self.snake and new_head != self.snake[-1]:
            self.game_over = True
            return
        self.snake.appendleft(new_head)
        if new_head == self.food:
            self.score += 1
            self.spawn_food()
        else:
            self.snake.pop()

    def draw(self):
        self.screen.fill((10, 10, 10))
        fx, fy = self.food
        pygame.draw.rect(self.screen, (200, 30, 30), (fx * self.cell_size, fy * self.cell_size, self.cell_size, self.cell_size))
        for i, (x, y) in enumerate(self.snake):
            color = (30, 200, 30) if i == 0 else (0, 180, 0)
            pygame.draw.rect(self.screen, color, (x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size))

        font = pygame.font.SysFont(None, 24)
        text = font.render(f'Score: {self.score}', True, (200, 200, 200))
        self.screen.blit(text, (5, 5))

        sp_text = font.render(f'Speed: {self.speed}', True, (200, 200, 200))
        sp_rect = sp_text.get_rect(topright=(self.width - 8, 6))
        self.screen.blit(sp_text, sp_rect)

        if self.hand_tracker and getattr(self.hand_tracker, 'fist', False):
            fist_text = font.render('FIST', True, (220, 60, 60))
        else:
            fist_text = font.render('OPEN', True, (60, 220, 100))
        self.screen.blit(fist_text, (8, 6))

        if self.hand_tracker:
            ht = self.hand_tracker
            with ht.lock:
                ft = ht.fold_threshold
                fc = ht.fist_count_required
            cfg_text = font.render(f'fold:{ft:.2f} req:{fc}', True, (200, 200, 160))
            cfg_rect = cfg_text.get_rect(topright=(self.width - 8, 28))
            self.screen.blit(cfg_text, cfg_rect)

        pygame.draw.rect(self.screen, (50, 50, 50), self.slider_rect)
        knob_pos = (self.knob_x, self.slider_rect.centery)
        pygame.draw.circle(self.screen, (200, 200, 200), knob_pos, 8)

        if self.game_over:
            go_font = pygame.font.SysFont(None, 48)
            go_text = go_font.render('GAME OVER - R to restart', True, (220, 220, 220))
            rect = go_text.get_rect(center=(self.width // 2, self.height // 2))
            self.screen.blit(go_text, rect)

        if self.paused or getattr(self.hand_tracker, '_calibrating', False):
            ov_font = pygame.font.SysFont(None, 36)
            msg = 'PAUSED - P to resume' if self.paused else 'CALIBRATING - hold steady'
            ov_text = ov_font.render(msg, True, (255, 220, 80))
            rect = ov_text.get_rect(center=(self.width // 2, 24))
            self.screen.blit(ov_text, rect)

        pygame.display.flip()

    def run(self):
        tick = 0
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.MOUSEBUTTONDOWN:
                    if self.slider_rect.collidepoint(event.pos):
                        self.dragging = True
                        self.knob_x = max(self.slider_rect.x, min(event.pos[0], self.slider_rect.right))
                        self.speed = self._knob_to_speed(self.knob_x)
                elif event.type == pygame.MOUSEBUTTONUP:
                    self.dragging = False
                elif event.type == pygame.MOUSEMOTION and self.dragging:
                    self.knob_x = max(self.slider_rect.x, min(event.pos[0], self.slider_rect.right))
                    self.speed = self._knob_to_speed(self.knob_x)

                self.handle_keyboard(event)

            self.handle_hand_direction()

            if tick % (60 // max(1, self.speed)) == 0:
                self.step()

            self.draw()
            self.clock.tick(60)
            tick += 1


def main():
    show_cam = True
    args = sys.argv[1:]
    test_mode = False
    test_seconds = 6.0
    if args and args[0] == '--test':
        test_mode = True
        if len(args) > 1:
            try:
                test_seconds = float(args[1])
            except Exception:
                pass

    ht = HandTracker(show_cam=show_cam)
    ht.start()

    if test_mode:
        def tracker_test(tracker, seconds):
            print(f'Running tracker test for {seconds} seconds...')
            t_end = time.time() + seconds
            while time.time() < t_end:
                with tracker.lock:
                    d = tracker.direction
                    mag = math.hypot(tracker.avg_dx, tracker.avg_dy)
                    minmag = tracker.min_magnitude
                    fist = tracker.fist
                    ft = tracker.fold_threshold
                    fc = tracker.fist_count_required
                print(f'Time {time.time():.2f} | Dir: {d} | mag: {mag:.4f} | min_mag: {minmag:.4f} | fist: {fist} | fold:{ft:.2f} req:{fc}')
                time.sleep(0.2)
            print('Tracker test finished.')

        try:
            tracker_test(ht, test_seconds)
        finally:
            ht.stop()
        return

    game = SnakeGame(grid_size=20, cell_size=24, speed=4, hand_tracker=ht)
    try:
        game.run()
    except Exception as e:
        print('Error:', e)
    finally:
        ht.stop()


if __name__ == '__main__':
    main()
