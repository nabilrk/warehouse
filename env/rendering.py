
import math
import os
import sys
import numpy as np
import six
from gymnasium import error

# Pyglet imports
try:
    import pyglet
    from pyglet.gl import *
except ImportError:
    raise ImportError("Cannot import pyglet. Please install it via 'pip install pyglet'.")

RAD2DEG = 57.29577951308232

# Colors
_BLACK = (0, 0, 0)
_WHITE = (255, 255, 255)
_GREEN = (0, 255, 0)
_RED = (255, 0, 0)
_YELLOW = (255, 255, 0) 
_BLUE = (0, 0, 255)

_BACKGROUND_COLOR = _WHITE
_GRID_COLOR = _BLACK

def get_display(spec):
    if spec is None:
        return None
    elif isinstance(spec, six.string_types):
        return pyglet.canvas.Display(spec)
    else:
        raise error.Error(f"Invalid display specification: {spec}. (Must be a string like :0 or None.)")

class Viewer(object):
    def __init__(self, world_size):
        display = get_display(None)
        self.rows, self.cols = world_size

        self.grid_size = 50
        self.icon_size = 20

        self.width = 1 + self.cols * (self.grid_size + 1)
        self.height = 1 + self.rows * (self.grid_size + 1)
        self.window = pyglet.window.Window(
            width=self.width, height=self.height, display=display, caption="Custom LBF Warehouse"
        )
        self.window.on_close = self.window_closed_by_user
        self.isopen = True

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        # Load icons
        # We'll use simple shapes if icons aren't available, or rely on original LBF icons if we can find them.
        # Since I cannot easily access the original LBF icon files from here to copy them, 
        # I will fall back to using geometric shapes (circles/squares) which is robust.
        # But wait, I can try to find them. The original file path was:
        # C:/Users/nabil/AppData/Local/Programs/Python/Python312/Lib/site-packages/lbforaging/foraging/icons
        # I can try to load from there if it exists.
        
        script_dir = os.path.dirname(__file__)
        # layout: env/rendering.py. 
        # original icons: .../site-packages/lbforaging/foraging/icons
        
        # Hardcoding the path to the original icons for now to "replicate" usage
        self.icons_path = r"C:\Users\nabil\AppData\Local\Programs\Python\Python312\Lib\site-packages\lbforaging\foraging\icons"
        
        if os.path.exists(self.icons_path):
             pyglet.resource.path = [self.icons_path]
             pyglet.resource.reindex()
             try:
                self.img_apple = pyglet.resource.image("apple.png")
                self.img_agent = pyglet.resource.image("agent.png")
                self.has_icons = True
             except:
                self.has_icons = False
        else:
             self.has_icons = False

    def close(self):
        self.window.close()

    def window_closed_by_user(self):
        self.isopen = False
        # exit() # Don't exit python, just close window

    def render(self, env, return_rgb_array=False):
        glClearColor(*_WHITE, 0)
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()

        self._draw_grid()
        self._draw_goal(env)
        self._draw_food(env)
        self._draw_players(env)

        if return_rgb_array:
            buffer = pyglet.image.get_buffer_manager().get_color_buffer()
            image_data = buffer.get_image_data()
            arr = np.frombuffer(image_data.get_data(), dtype=np.uint8)
            arr = arr.reshape(buffer.height, buffer.width, 4)
            arr = arr[::-1, :, 0:3]
            self.window.flip()
            return arr
        
        self.window.flip()
        return self.isopen

    def _draw_grid(self):
        batch = pyglet.graphics.Batch()
        # vertical lines
        for r in range(self.rows + 1):
            batch.add(
                2, gl.GL_LINES, None,
                ("v2f", (0, (self.grid_size + 1) * r + 1, (self.grid_size + 1) * self.cols, (self.grid_size + 1) * r + 1)),
                ("c3B", (*_BLACK, *_BLACK)),
            )
        # horizontal lines
        for c in range(self.cols + 1):
            batch.add(
                2, gl.GL_LINES, None,
                ("v2f", ((self.grid_size + 1) * c + 1, 0, (self.grid_size + 1) * c + 1, (self.grid_size + 1) * self.rows)),
                ("c3B", (*_BLACK, *_BLACK)),
            )
        batch.draw()

    def _draw_goal(self, env):
        if hasattr(env, 'goal_position') and env.goal_position:
            r, c = env.goal_position
            # Draw Green Square for Goal
            # Coordinates (bottom-left origin in pyglet)
            # Row r=0 is top? LBF environment structure:
            # self._draw_food uses: self.height - (self.grid_size + 1) * (row + 1)
            # So row 0 is at the top.
            
            x = (self.grid_size + 1) * c + 1
            y = self.height - (self.grid_size + 1) * (r + 1) + 1
            
            # Draw filled rect
            quad = pyglet.graphics.vertex_list(4,
                ('v2f', [x, y, x + self.grid_size, y, x + self.grid_size, y + self.grid_size, x, y + self.grid_size]),
                ('c3B', (*_GREEN, *_GREEN, *_GREEN, *_GREEN))
            )
            quad.draw(GL_QUADS)
            
            # Label G
            label = pyglet.text.Label(
                "G", font_name="Arial", font_size=20, bold=True,
                x=x + self.grid_size//2, y=y + self.grid_size//2,
                anchor_x="center", anchor_y="center", color=(0,0,0,255)
            )
            label.draw()

    def _draw_food(self, env):
        if not hasattr(env, 'field'): return
        
        idxes = list(zip(*env.field.nonzero()))
        batch = pyglet.graphics.Batch()
        sprites = []
        
        for row, col in idxes:
            x = (self.grid_size + 1) * col
            y = self.height - (self.grid_size + 1) * (row + 1)
            
            # Highlight if carried
            if (row, col) in env.carrying:
                # Draw yellow background/halo
                # Since sprites are in batch, we can't easily draw primitives under them in same batch call mixed
                # Draw halo immediately
                quad = pyglet.graphics.vertex_list(4,
                    ('v2f', [x, y, x + self.grid_size, y, x + self.grid_size, y + self.grid_size, x, y + self.grid_size]),
                    ('c3B', (*_YELLOW, *_YELLOW, *_YELLOW, *_YELLOW))
                )
                quad.draw(GL_QUADS)

            if self.has_icons:
                s = pyglet.sprite.Sprite(self.img_apple, x, y, batch=batch)
                s.update(scale=self.grid_size / s.width)
                sprites.append(s)
            else:
                 # Draw red circle fallback
                 # ... handled by not adding sprite, maybe draw primitive later?
                 # For now assuming icons exist or we draw circle manually
                 pass

        if self.has_icons:
            batch.draw()
            
        # If no icons, draw circles for food
        if not self.has_icons:
             for row, col in idxes:
                x = (self.grid_size + 1) * col + self.grid_size//2
                y = self.height - (self.grid_size + 1) * (row + 1) + self.grid_size//2
                self._draw_circle(x, y, self.grid_size//3, _RED)

        # Draw Labels
        for row, col in idxes:
            self._draw_badge(row, col, env.field[row, col])

    def _draw_players(self, env):
        batch = pyglet.graphics.Batch()
        sprites = []
        for player in env.players:
            row, col = player.position
            x = (self.grid_size + 1) * col
            y = self.height - (self.grid_size + 1) * (row + 1)
            
            if self.has_icons:
                s = pyglet.sprite.Sprite(self.img_agent, x, y, batch=batch)
                s.update(scale=self.grid_size / s.width)
                sprites.append(s)
        
        if self.has_icons:
            batch.draw()
        else:
             for player in env.players:
                row, col = player.position
                x = (self.grid_size + 1) * col + self.grid_size//2
                y = self.height - (self.grid_size + 1) * (row + 1) + self.grid_size//2
                self._draw_circle(x, y, self.grid_size//3, _BLUE)

        for p in env.players:
            self._draw_badge(*p.position, p.level)

    def _draw_circle(self, x, y, radius, color):
        resolution = 20
        verts = []
        for i in range(resolution):
            angle = 2 * math.pi * i / resolution
            vx = radius * math.cos(angle) + x
            vy = radius * math.sin(angle) + y
            verts += [vx, vy]
        circle = pyglet.graphics.vertex_list(resolution, ("v2f", verts))
        glColor3ub(*color)
        circle.draw(GL_POLYGON)

    def _draw_badge(self, row, col, level):
        resolution = 6
        radius = self.grid_size / 5

        badge_x = col * (self.grid_size + 1) + (3 / 4) * (self.grid_size + 1)
        badge_y = (
            self.height
            - (self.grid_size + 1) * (row + 1)
            + (1 / 4) * (self.grid_size + 1)
        )

        verts = []
        for i in range(resolution):
            angle = 2 * math.pi * i / resolution
            x = radius * math.cos(angle) + badge_x
            y = radius * math.sin(angle) + badge_y
            verts += [x, y]
        
        circle = pyglet.graphics.vertex_list(resolution, ("v2f", verts))
        glColor3ub(*_WHITE)
        circle.draw(GL_POLYGON)
        glColor3ub(*_BLACK)
        circle.draw(GL_LINE_LOOP)
        
        label = pyglet.text.Label(
            str(level), font_name="Times New Roman", font_size=12, bold=True,
            x=badge_x, y=badge_y + 2,
            anchor_x="center", anchor_y="center",
            color=(*_BLACK, 255),
        )
        label.draw()
