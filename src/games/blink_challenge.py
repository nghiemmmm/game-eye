import time
import random
import logging

log = logging.getLogger(__name__)

class BlinkChallenge:
    """
    Game 4: Blink Rhythm Challenge & Fatigue Monitor.
    Spawns falling rhythm targets. User must blink or wink when they align with the hit zone.
    Monitors reaction latency and fatigue levels based on eye closure speed characteristics.
    """
    def __init__(self, screen_width, screen_height):
        self.width = screen_width
        self.height = screen_height
        
        self.active_mode = 'single'  # 'single', 'double', 'rhythm', 'speed'
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        
        # Rating counters
        self.perfect_count = 0
        self.great_count = 0
        self.good_count = 0
        self.miss_count = 0
        self.missed_timing_count = 0
        
        self.focus_start_time = time.time()
        
        # Rhythm target templates: each target has (id, type, spawn_time, target_time, cleared)
        self.targets = []
        self.next_target_id = 0
        self.spawn_interval = 2.0  # seconds between targets
        self.last_spawn_time = time.time()
        
        # Hitzone parameters
        self.hitzone_y = int(self.height * 0.80)
        self.tolerance_s = 0.35  # hit margin in seconds

        # Fatigue tracking
        self.reaction_times = []
        self.fatigue_index = 0.0  # Percentage indicating progressive fatigue (0% to 100%)

    def select_mode(self, mode):
        """Switches active sub-mode and resets targets and counters."""
        if mode not in ['single', 'double', 'rhythm', 'speed']:
            log.error(f"Invalid blink mode: {mode}")
            return
        if self.active_mode == mode:
            return
        log.info(f"Blink challenge mode switching: {self.active_mode} -> {mode}")
        self.active_mode = mode
        self.reset()

    def update_targets(self):
        """
        Spawns and updates the positions of rhythm targets based on active mode.
        Removes targets that have fallen past the screen boundaries.
        Also registers 'Misses' for targets that were not hit in time.
        """
        now = time.time()
        
        # 1. Handle auto-misses for expired targets
        for t in self.targets:
            if not t['cleared'] and (now - t['target_time']) > self.tolerance_s:
                t['cleared'] = True  # Mark as processed to prevent double penalty
                self.combo = 0
                self.miss_count += 1
                self.missed_timing_count += 1
                log.info(f"Target {t['id']} expired. Miss registered.")

        # 2. Spawn strategy based on active mode
        if self.active_mode == 'speed':
            # Adaptive speed: interval starts at 2.0s, decreases with hits
            self.spawn_interval = max(0.4, 2.0 - (self.perfect_count + self.great_count + self.good_count) * 0.05)
        elif self.active_mode == 'rhythm':
            # 120 BPM beat interval = 0.5s or 1.0s
            self.spawn_interval = 0.8  # fast rhythmic drop
        else:
            self.spawn_interval = 2.0

        if now - self.last_spawn_time >= self.spawn_interval:
            target_types = ['blink', 'wink_left', 'wink_right']
            
            if self.active_mode == 'double':
                # Double mode: spawn two targets in different lanes
                type1 = random.choice(target_types)
                remaining_types = [t for t in target_types if t != type1]
                type2 = random.choice(remaining_types)
                
                # Spawn target 1
                self.targets.append({
                    'id': self.next_target_id,
                    'type': type1,
                    'spawn_time': now,
                    'target_time': now + 3.0,
                    'cleared': False
                })
                self.next_target_id += 1
                
                # Spawn target 2
                self.targets.append({
                    'id': self.next_target_id,
                    'type': type2,
                    'spawn_time': now,
                    'target_time': now + 3.0,
                    'cleared': False
                })
                self.next_target_id += 1
            else:
                # Single / Rhythm / Speed modes: spawn 1 target
                t_type = random.choice(target_types)
                self.targets.append({
                    'id': self.next_target_id,
                    'type': t_type,
                    'spawn_time': now,
                    'target_time': now + 3.0,
                    'cleared': False
                })
                self.next_target_id += 1
                
            self.last_spawn_time = now

        # Prune fully expired targets from the tracking array
        self.targets = [t for t in self.targets if now - t['target_time'] <= self.tolerance_s]
        
        return self.targets

    def register_blink_event(self, event_type):
        """
        Evaluates a user blink action against active falling targets.
        Categorizes hit precision into Perfect, Great, Good, or Miss.
        """
        now = time.time()
        hit = False
        hit_latency = 0.0
        rating = 'miss'
        score_added = 0

        for t in self.targets:
            if t['cleared'] or t['type'] != event_type:
                continue

            # Calculate precise time difference to target hit frame
            time_diff = abs(now - t['target_time'])
            if time_diff <= self.tolerance_s:
                t['cleared'] = True
                hit = True
                hit_latency = time_diff
                self.reaction_times.append(hit_latency)
                
                # Assign Timing Rating Category
                if hit_latency <= 0.10:
                    rating = 'perfect'
                    self.perfect_count += 1
                    base_pts = 100
                elif hit_latency <= 0.20:
                    rating = 'great'
                    self.great_count += 1
                    base_pts = 75
                else:
                    rating = 'good'
                    self.good_count += 1
                    base_pts = 50
                
                # Combo multiplier system
                self.combo += 1
                self.max_combo = max(self.max_combo, self.combo)
                
                score_added = base_pts + (self.combo * 5)
                self.score += score_added
                
                # Update progressive fatigue index
                self._calculate_fatigue()
                break

        if not hit:
            # Missed click: reset combo
            self.combo = 0
            self.miss_count += 1

        focus_duration = time.time() - self.focus_start_time

        return {
            'hit': hit,
            'event_type': event_type,
            'rating': rating,
            'score': self.score,
            'score_added': score_added,
            'combo': self.combo,
            'max_combo': self.max_combo,
            'latency_ms': int(hit_latency * 1000) if hit else 0,
            'fatigue_index': float(round(self.fatigue_index, 1)),
            'perfect_count': self.perfect_count,
            'great_count': self.great_count,
            'good_count': self.good_count,
            'miss_count': self.miss_count,
            'missed_timing_count': self.missed_timing_count,
            'focus_duration': float(round(focus_duration, 1))
        }

    def _calculate_fatigue(self):
        """
        Estimates fatigue index based on the rolling average of reaction times 
        and progressive slowing of blink response times.
        """
        if len(self.reaction_times) < 5:
            self.fatigue_index = 0.0
            return

        recent = self.reaction_times[-3:]
        baseline = self.reaction_times[:-3]
        
        avg_recent = sum(recent) / len(recent)
        avg_baseline = sum(baseline) / len(baseline) if baseline else avg_recent

        if avg_recent > avg_baseline:
            slowing_ratio = (avg_recent - avg_baseline) / max(0.1, avg_baseline)
            self.fatigue_index = min(100.0, slowing_ratio * 100.0)
        else:
            self.fatigue_index = max(0.0, self.fatigue_index - 5.0)

    def reset(self):
        """Fully resets all telemetry counters and active target queues."""
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.perfect_count = 0
        self.great_count = 0
        self.good_count = 0
        self.miss_count = 0
        self.missed_timing_count = 0
        self.focus_start_time = time.time()
        self.targets.clear()
        self.next_target_id = 0
        self.last_spawn_time = time.time()
        self.reaction_times.clear()
        self.fatigue_index = 0.0
