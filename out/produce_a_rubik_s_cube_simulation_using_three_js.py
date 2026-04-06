import math
import pygame
import pygame.gfxdraw
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

class RubiksCube:
    def __init__(self):
        self.cube = [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
            [12, 13, 14, 15]
        ]
        self.colors = {
            0: (1, 0, 0), 1: (0, 1, 0), 2: (0, 0, 1), 3: (1, 1, 0),
            4: (1, 0, 1), 5: (0, 1, 1), 6: (1, 1, 1), 7: (0, 0, 0)
        }
    
    def rotate(self, face, direction):
        if face == 'U':
            self.cube[0] = [self.cube[0][i] for i in (1, 3, 2, 0)]
        elif face == 'D':
            self.cube[1] = [self.cube[1][i] for i in (3, 1, 0, 2)]
        elif face == 'L':
            self.cube[2] = [self.cube[2][i] for i in (1, 3, 2, 0)]
        elif face == 'R':
            self.cube[3] = [self.cube[3][i] for i in (3, 1, 0, 2)]
        elif face == 'F':
            self.cube[4] = [self.cube[4][i] for i in (1, 3, 2, 0)]
        elif face == 'B':
            self.cube[5] = [self.cube[5][i] for i in (3, 1, 0, 2)]
        if direction == 'CW':
            pass
        elif direction == 'CCW':
            pass

def main():
    pygame.init()
    display = (800, 600)
    pygame.display.set_mode(display, DOUBLEBUF|OPENGL)
    gluPerspective(45, (display[0]/display[1]), 0.1, 50.0)
    glTranslatef(0.0, 0.0, -5)

    cube = RubiksCube()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
        
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)

        glBegin(GL_QUADS)
        for i in range(6):
            color = cube.colors[i]
            for j in range(4):
                glVertex3f(cube.cube[i][j][0], cube.cube[i][j][1], cube.cube[i][j][2])
        glEnd()

        pygame.display.flip()
        pygame.time.wait(10)

if __name__ == "__main__":
    main()