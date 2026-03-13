import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np
import heapq
import time
import math
def manhattan_distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
def euclidean_distance(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)
def a_star_search(start, goal, grid, heuristic='manhattan', movement='4dir'):
    rows, cols = grid.shape
    if movement == '4dir':
        neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        move_cost = lambda dx, dy: 1.0
    else:
        neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1),
                     (1, 1), (1, -1), (-1, 1), (-1, -1)]
        move_cost = lambda dx, dy: 1.0 if dx == 0 or dy == 0 else math.sqrt(2)
    if heuristic == 'manhattan':
        h_func = manhattan_distance
    else:
        h_func = euclidean_distance
    open_heap = []
    heapq.heappush(open_heap, (0 + h_func(start, goal), 0, start))
    came_from = {}
    g = {start: 0.0}
    expanded_count = 0
    frontier_max = 1
    t0 = time.time()
    while open_heap:
        f_current, g_current, current = heapq.heappop(open_heap)
        expanded_count += 1

        if current == goal:
            path = []
            node = current
            while node in came_from:
                path.append(node)
                node = came_from[node]
            path.append(start)
            path.reverse()
            search_time = time.time() - t0
            return path, expanded_count, frontier_max, search_time

        for dx, dy in neighbors:
            nx, ny = current[0] + dx, current[1] + dy

            if 0 <= nx < rows and 0 <= ny < cols and grid[nx, ny] == 0:
                step_cost = move_cost(dx, dy)
                tentative_g = g[current] + step_cost

                if tentative_g < g.get((nx, ny), float('inf')):
                    came_from[(nx, ny)] = current
                    g[(nx, ny)] = tentative_g
                    f_new = tentative_g + h_func((nx, ny), goal)
                    heapq.heappush(open_heap, (f_new, tentative_g, (nx, ny)))
                    frontier_max = max(frontier_max, len(open_heap))

    search_time = time.time() - t0
    return None, expanded_count, frontier_max, search_time
if __name__ == "__main__":
    size = 10
    grid = np.zeros((size, size), dtype=int)
    obstacles = [(0, 4),(1, 1), (1, 4), (2, 2), (2, 4), (3, 0),
                 (4, 0),(4, 4), (4, 5), (5, 0), (6, 3), (6, 5),
                 (6, 7),(6, 9), (8, 8),]
    for r, c in obstacles:
        grid[r, c] = 1
    start = (0, 0)
    goal = (9, 9)
    configs = [
        {'heu': 'manhattan', 'mov': '4dir', 'title': '四方向 + 曼哈顿距离'},
        {'heu': 'euclidean', 'mov': '8dir', 'title': '八方向 + 欧几里得距离'}
    ]
    plt.figure(figsize=(12, 5))
    for idx, cfg in enumerate(configs, 1):
        print(f"\n=== 配置 {idx}: {cfg['title']} ===")
        path, expanded, frontier_max, search_time = a_star_search(
            start, goal, grid,
            heuristic=cfg['heu'],
            movement=cfg['mov']
        )
        if path:
            print(f"有解")
            print(f"搜索耗时: {search_time:.6f} 秒")
            print(f"扩展节点数: {expanded}")
            print(f"开放列表最大长度: {frontier_max}")
            print(f"路径长度 (步数): {len(path)-1}")
        else:
            print("无解")
            path = []
        plt.subplot(1, 2, idx)
        plt.imshow(grid, cmap="Greys", origin="upper")
        plt.scatter(start[1], start[0], c="red", marker="o", s=150, label="起点")
        plt.scatter(goal[1], goal[0], c="green", marker="X", s=150, label="终点")
        if path:
            xs = [c for (r, c) in path]
            ys = [r for (r, c) in path]
            plt.plot(xs, ys, color="cyan", linewidth=2, marker="o", markersize=4)
        plt.grid(which="both", color="black", linewidth=0.5)
        plt.xticks(np.arange(-0.5, size, 1))
        plt.yticks(np.arange(-0.5, size, 1))
        plt.gca().set_xticklabels([])
        plt.gca().set_yticklabels([])
        plt.title(cfg['title'])
        plt.legend()
    plt.tight_layout()
    plt.show()