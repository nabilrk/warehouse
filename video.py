import pygame
import cv2
import numpy as np
import time

# Initialize Pygame
pygame.init()
screen = pygame.display.set_mode((800, 600))
clock = pygame.time.Clock()

# Set up video writer for MP4
FPS = 30  # Target frame rate (adjust as needed)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output.mp4", fourcc, FPS, (800, 600))

running = True
last_time = time.time()

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Example: Draw something on the Pygame screen
    screen.fill((0, 0, 0))  # Clear screen with black
    pygame.draw.circle(screen, (255, 0, 0), (400, 300), 50)  # Draw a red circle
    pygame.display.flip()

    # Capture the Pygame surface
    frame = pygame.surfarray.array3d(screen)
    frame = np.transpose(frame, (1, 0, 2))  # Transpose to correct orientation
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # Convert RGB to BGR for OpenCV

    # Write frame to video
    out.write(frame)

    # Control frame rate
    clock.tick(FPS)  # Limit to the target FPS

    # Optional: Print actual FPS for debugging
    current_time = time.time()
    if current_time - last_time >= 1.0:
        print(f"Actual FPS: {clock.get_fps():.2f}")
        last_time = current_time

# Clean up
out.release()
cv2.destroyAllWindows()
pygame.quit()