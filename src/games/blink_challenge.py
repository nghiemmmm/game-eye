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
        
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        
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

    def update_targets(self):
        """
        Spawns and updates the positions of rhythm targets.
        Removes targets that have fallen past the screen boundaries.
        """
        now = time.time()
        
        # Spawn new target periodically
        if now - self.last_spawn_time >= self.spawn_interval:
            target_type = random.choice(['blink', 'wink_left', 'wink_right'])
            # Target will hit the zone in 3.0 seconds
            self.targets.append({
                'id': self.next_target_id,
                'type': target_type,
                'spawn_time': now,
                'target_time': now + 3.0,
                'cleared': False
            })
            self.next_target_id += 1
            self.last_spawn_time = now

        # Prune missed targets that fell past the tolerance window
        self.targets = [t for t in self.targets if now - t['target_time'] <= self.tolerance_s]
        
        return self.targets

    def register_blink_event(self, event_type):
        """
        Evaluates a user blink action against active falling targets.
        
        :param event_type: 'blink', 'wink_left', 'wink_right'
        :return: Dict summarizing performance (hit/miss, score, latency, fatigue)
        """
        now = time.time()
        hit = False
        hit_latency = 0.0

        for t in self.targets:
            if t['cleared'] or t['type'] != event_type:
                continue

            # Calculate time difference to target hit frame
            time_diff = abs(now - t['target_time'])
            if time_diff <= self.tolerance_s:
                t['cleared'] = True
                hit = True
                hit_latency = time_diff
                self.reaction_times.append(hit_latency)
                
                # Award score based on accuracy
                accuracy_pts = int(max(0, 100 * (1.0 - time_diff / self.tolerance_s)))
                self.combo += 1
                self.max_combo = max(self.max_combo, self.combo)
                self.score += accuracy_pts + (self.combo * 5)
                
                # Update progressive fatigue index
                self._calculate_fatigue()
                break

        if not hit:
            # Missed hit: reset combo
            self.combo = 0

        return {
            'hit': hit,
            'event_type': event_type,
            'score': self.score,
            'combo': self.combo,
            'max_combo': self.max_combo,
            'latency_ms': int(hit_latency * 1000) if hit else 0,
            'fatigue_index': float(round(self.fatigue_index, 1))
        }

    def _calculate_fatigue(self):
        """
        Estimates fatigue index based on the rolling average of reaction times 
        and progressive slowing of blink response times.
        """
        if len(self.reaction_times) < 5:
            self.fatigue_index = 0.0
            return

        # Simple indicator: compare recent 3 reaction times to previous baseline
        recent = self.reaction_times[-3:]
        baseline = self.reaction_times[:-3]
        
        avg_recent = sum(recent) / len(recent)
        avg_baseline = sum(baseline) / len(baseline) if baseline else avg_recent

        # If reaction time increases (e.g. up to double the baseline), fatigue climbs to 100%
        if avg_recent > avg_baseline:
            slowing_ratio = (avg_recent - avg_baseline) / max(0.1, avg_baseline)
            self.fatigue_index = min(100.0, slowing_ratio * 100.0)
        else:
            self.fatigue_index = max(0.0, self.fatigue_index - 5.0)

    def reset(self):
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.targets.clear()
        self.next_target_id = 0
        self.last_spawn_time = time.time()
        self.reaction_times.clear()
        self.fatigue_index = 0.0
