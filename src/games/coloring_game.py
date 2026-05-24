import math
import logging

log = logging.getLogger(__name__)

class ColoringGame:
    """
    Game 3: Eye Coloring Mode.
    Users select regions on a screen by gazing (Dwell) and blink to fill with color.
    Tracks region hover state, color state, and final completion percentage.
    """
    def __init__(self, screen_width, screen_height):
        self.width = screen_width
        self.height = screen_height
        
        self.score = 0
        self.hovered_region_id = None
        self.regions = []
        
        self._initialize_regions()
        # Palette of vibrant cyber HSL colors
        self.colors_palette = [
            "#FF007F", # Neon Pink
            "#00E5FF", # Neon Cyan
            "#FFD600", # Yellow
            "#00FF66", # Green
            "#7A00FF", # Purple
            "#FF6C00"  # Orange
        ]
        self.active_color_idx = 0

    def _initialize_regions(self):
        """Initializes a geometric flower layout in the center of the screen."""
        cx = self.width // 2
        cy = self.height // 2
        
        # Scale sizing based on screen bounds
        radius_petals = int(min(self.width, self.height) * 0.18)
        radius_center = int(min(self.width, self.height) * 0.12)
        
        # 6 Outer petals
        for i in range(6):
            angle = i * (2.0 * math.pi / 6.0)
            px = int(cx + radius_petals * math.cos(angle))
            py = int(cy + radius_petals * math.sin(angle))
            self.regions.append({
                'id': i,
                'name': f"Petal {i+1}",
                'x': px,
                'y': py,
                'radius': int(radius_petals * 0.70),
                'color': None
            })
            
        # 1 Center core
        self.regions.append({
            'id': 6,
            'name': "Flower Center",
            'x': cx,
            'y': cy,
            'radius': radius_center,
            'color': None
        })

    def check_hover(self, x, y):
        """
        Calculates which region the gaze coordinates are currently hovering over.
        
        :param x: Gaze cursor X
        :param y: Gaze cursor Y
        :return: Hovered region dict or None
        """
        self.hovered_region_id = None
        for r in self.regions:
            dist = math.sqrt((x - r['x'])**2 + (y - r['y'])**2)
            if dist <= r['radius']:
                self.hovered_region_id = r['id']
                return r
        return None

    def trigger_fill(self):
        """
        Fills the currently hovered region with the active palette color.
        Advances the active color.
        """
        if self.hovered_region_id is None:
            return None

        region = self.regions[self.hovered_region_id]
        if region['color'] is None:
            # Region colored for the first time, award score
            color = self.colors_palette[self.active_color_idx]
            region['color'] = color
            self.score += 50
            
            # Advance palette color
            self.active_color_idx = (self.active_color_idx + 1) % len(self.colors_palette)
            log.info(f"Colored region {region['name']} with {color}")
            return region
        return None

    def get_completion_percentage(self):
        """Returns the ratio of regions colored."""
        colored_count = sum(1 for r in self.regions if r['color'] is not None)
        return int(round((colored_count / len(self.regions)) * 100.0))

    def reset(self):
        for r in self.regions:
            r['color'] = None
        self.score = 0
        self.hovered_region_id = None
        self.active_color_idx = 0
