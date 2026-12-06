import argparse
import json
import os
import threading
import time

import numpy as np
import torch
import trimesh
import viser

import engine as E

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument('--device', default='cuda')
p.add_argument('--port', type=int, default=8080)
p.add_argument('--prompt', default='The person walks.')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--stock', type=int, default=3)
p.add_argument('--switch-offset', type=int, default=2)
args = p.parse_args()

PROMPTS = json.load(open(os.path.join(HERE, 'prompts.json')))
FPU = E.FRAMES_PER_UNIT
CHAINS = {"spine": ([15, 0, 1, 2, 3, 4, 5, 6], (220, 90, 120)), "r_arm": ([3, 11, 12, 13, 14], (235, 120, 40)),
          "l_arm": ([3, 7, 8, 9, 10], (240, 165, 90)), "r_leg": ([15, 20, 21, 22, 23], (60, 120, 190)),
          "l_leg": ([15, 16, 17, 18, 19], (60, 165, 140))}
HEAD, HEAD_COL = 6, (140, 90, 190)
BONES, JCOL = [], {}
for name, (c, col) in CHAINS.items():
    for p_, q in zip(c[:-1], c[1:]):
        BONES.append((p_, q, col))
    for j in c[1:] if name != "spine" else c:
        JCOL.setdefault(j, col)
JCOL[HEAD] = HEAD_COL
BP = np.array([b[0] for b in BONES])
BQ = np.array([b[1] for b in BONES])
R_JOINT, R_HEAD, R_BONE = 0.045, 0.07, 0.03
TICK_HZ = 60
CAM_TAU = 0.35


def catmull_rom(p0, p1, p2, p3, u):
    return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                  + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)


def bone_transforms(J):
    a, b = J[BP], J[BQ]
    d = b - a
    L = np.linalg.norm(d, axis=1)
    z = d / np.maximum(L, 1e-8)[:, None]
    ez = np.array([0.0, 0.0, 1.0])
    axis = np.cross(np.broadcast_to(ez, z.shape), z)
    s = np.linalg.norm(axis, axis=1)
    c = z[:, 2]
    ang = np.arctan2(s, c)
    axis = np.where(s[:, None] > 1e-8, axis / np.maximum(s, 1e-8)[:, None], np.array([1.0, 0.0, 0.0]))
    wxyz = np.concatenate([np.cos(ang / 2)[:, None], axis * np.sin(ang / 2)[:, None]], 1)
    scale = np.stack([np.full_like(L, R_BONE), np.full_like(L, R_BONE), L], 1)
    return (a + b) / 2, wxyz, scale


class Demo:
    def __init__(self):
        print(f'loading MotionEVA on {args.device} ...', flush=True)
        self.m = E.MotionEVA(args.device)
        self.fps, self.nj = self.m.fps, self.m.nj
        for c in PROMPTS:
            self.m.encode(c)
        self.st = E.Stream(self.m)
        self._warmup()
        self.lock = threading.Lock()
        self.stock, self.switch_offset = args.stock, args.switch_offset
        self.prompt = args.prompt
        self.pending = None
        self.restart_req = False
        self.playing = False
        self.cam_az, self.cam_el, self.cam_dist = 35.0, 20.0, 4.5
        self.cam_target = None
        self.unit_ms = []
        self.server = viser.ViserServer(host='0.0.0.0', port=args.port)
        self.server.scene.set_up_direction('+y')
        self.server.on_client_connect(self._on_connect)
        self._scene()
        self._gui()
        self._reset()
        self.cam_target = None
        threading.Thread(target=self._gen_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()
        print(f'ready: http://localhost:{args.port}', flush=True)

    def _warmup(self):
        c = self.st.add_caption('stand')
        for _ in range(4):
            self.st.unit(c)
        if self.m.dev.type == 'cuda':
            torch.cuda.synchronize()
        self.st.begin()

    def _scene(self):
        sc = self.server.scene
        sc.add_grid('/floor', width=60.0, height=60.0, plane='xz', cell_size=0.5, section_size=1.0,
                    position=(0.0, 0.0, 0.0))
        sph = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        cyl = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=20)
        J = self.m.stand_joints
        self.joints_mesh = sc.add_batched_meshes_simple(
            '/body/joints', vertices=sph.vertices, faces=sph.faces,
            batched_wxyzs=np.tile([1.0, 0.0, 0.0, 0.0], (self.nj, 1)), batched_positions=J,
            batched_scales=np.array([[R_HEAD if j == HEAD else R_JOINT] * 3 for j in range(self.nj)]),
            batched_colors=np.array([JCOL[j] for j in range(self.nj)], dtype=np.uint8))
        pos, wxyz, scale = bone_transforms(J)
        self.bones_mesh = sc.add_batched_meshes_simple(
            '/body/bones', vertices=cyl.vertices, faces=cyl.faces, batched_wxyzs=wxyz, batched_positions=pos,
            batched_scales=scale, batched_colors=np.array([b[2] for b in BONES], dtype=np.uint8))

    def _cam_offset(self):
        az, el = np.radians(self.cam_az), np.radians(self.cam_el)
        return self.cam_dist * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])

    def _place_camera(self, clients=None):
        t = self.cam_target if self.cam_target is not None else np.array([0.0, 0.9, 0.0])
        off = self._cam_offset()
        for client in (clients if clients is not None else list(self.server.get_clients().values())):
            try:
                with client.atomic():
                    client.camera.look_at = t
                    client.camera.position = t + off
            except Exception as e:
                print(f'camera of client {getattr(client, "client_id", "?")}: {e}', flush=True)

    def _on_connect(self, client):
        self._place_camera([client])

    def _set_pose(self, J):
        pos, wxyz, scale = bone_transforms(J)
        with self.server.atomic():
            self.joints_mesh.batched_positions = J
            self.bones_mesh.batched_positions = pos
            self.bones_mesh.batched_wxyzs = wxyz
            self.bones_mesh.batched_scales = scale

    def _track(self, J, dt):
        tgt = np.array([J[0, 0], 0.9, J[0, 2]])
        a = 1.0 - np.exp(-max(dt, 0.0) / CAM_TAU)
        self.cam_target = tgt if self.cam_target is None else self.cam_target + a * (tgt - self.cam_target)

    def _gui(self):
        g = self.server.gui
        g.add_markdown('**MotionEVA interactive demo**')
        with g.add_folder('Playback'):
            self.b_play = g.add_button('Play')
            self.b_restart = g.add_button('Restart')
        with g.add_folder('Camera', expand_by_default=False):
            self.s_az = g.add_slider('Azimuth (deg)', min=-180, max=180, step=5, initial_value=self.cam_az)
            self.s_el = g.add_slider('Elevation (deg)', min=0, max=80, step=5, initial_value=self.cam_el)
            self.s_dist = g.add_slider('Distance (m)', min=1.5, max=12.0, step=0.5, initial_value=self.cam_dist)
        with g.add_folder('Text Prompt'):
            self.md_active = g.add_markdown('')
            self.t_prompt = g.add_text('Prompt Text', initial_value=self.prompt)
            self.b_update = g.add_button('Update Text Prompt', color='green')
        with g.add_folder('Prompt List'):
            for c in PROMPTS:
                b = g.add_button(c)
                b.on_click(lambda _, c=c: self._set_prompt(c))
        with g.add_folder('Stats'):
            self.md_stats = g.add_markdown('')
        with g.add_folder('Settings', expand_by_default=False):
            self.n_stock = g.add_number('Units made ahead', initial_value=self.stock, min=1, max=10, step=1)
            self.n_switch_offset = g.add_number('Units kept on a new prompt', initial_value=self.switch_offset,
                                                min=1, max=4, step=1)
            self.n_seed = g.add_number('Seed (used at Restart)', initial_value=args.seed, min=0, max=10 ** 6, step=1)

        @self.b_play.on_click
        def _(_):
            self.playing = not self.playing
            self.b_play.label = 'Pause' if self.playing else 'Play'

        @self.b_restart.on_click
        def _(_):
            self.restart_req = True

        for s_ in (self.s_az, self.s_el, self.s_dist):
            @s_.on_update
            def _(_):
                self.cam_az, self.cam_el, self.cam_dist = self.s_az.value, self.s_el.value, self.s_dist.value
                self._place_camera()

        @self.b_update.on_click
        def _(_):
            self._set_prompt(self.t_prompt.value.strip())

        @self.n_stock.on_update
        def _(_):
            self.stock = int(self.n_stock.value)

        @self.n_switch_offset.on_update
        def _(_):
            self.switch_offset = int(self.n_switch_offset.value)

    def _set_prompt(self, text):
        if text:
            self.t_prompt.value = text
            self.pending = text

    def _reset(self):
        self.st.begin(int(self.n_seed.value) if hasattr(self, 'n_seed') else args.seed)
        with self.lock:
            self.frames, self.unit_start, self.unit_text = [], [], []
            self.play = -1
            self.pos = -1.0
            self.frozen_s = 0.0
            self.cap = self.st.add_caption(self.prompt)
            self.cap_text = self.prompt
        self.md_active.content = f'**Active prompt:** {self.prompt}'
        self._set_pose(self.m.stand_joints)
        self.cam_target = None

    def _on_prompt(self, text):
        cap = self.st.add_caption(text)
        with self.lock:
            n_made = len(self.unit_start)
            u = self.play // FPU if self.play >= 0 else -1
            n_keep = min(n_made, u + self.switch_offset)
            if n_keep < n_made:
                del self.frames[self.unit_start[n_keep]:]
                del self.unit_start[n_keep:]
                del self.unit_text[n_keep:]
            self.cap, self.cap_text, self.prompt = cap, text, text
        self.st.rollback(n_keep)
        self.md_active.content = f'**Active prompt:** {text}'

    def _gen_loop(self):
        while True:
            try:
                if self.restart_req:
                    self.restart_req = False
                    self.playing = False
                    self.b_play.label = 'Play'
                    self._reset()
                    continue
                if self.pending is not None:
                    text, self.pending = self.pending, None
                    self._on_prompt(text)
                with self.lock:
                    ahead = len(self.frames) - 1 - self.play
                if ahead >= self.stock * FPU:
                    time.sleep(0.002)
                    continue
                t0 = time.perf_counter()
                _, joints = self.st.unit(self.cap)
                J = joints.cpu().numpy()
                self.unit_ms.append(1000 * (time.perf_counter() - t0))
                self.unit_ms = self.unit_ms[-200:]
                with self.lock:
                    self.unit_start.append(len(self.frames))
                    self.unit_text.append(self.cap_text)
                    self.frames.extend(list(J))
                    n = len(self.unit_start)
                self.st.commit(n)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.md_stats.content = f'**error:** {e}'
                time.sleep(1.0)

    def _play_loop(self):
        last = nxt = time.perf_counter()
        k = 0
        fps = self.fps
        while True:
            nxt += 1.0 / TICK_HZ
            now = time.perf_counter()
            dt, last = now - last, now
            J = None
            with self.lock:
                F, n = self.frames, len(self.frames)
                if self.playing and n > 0:
                    if self.pos < 0:
                        self.pos = 0.0
                    else:
                        want = self.pos + dt * fps
                        if want > n - 1:
                            self.frozen_s += (want - (n - 1)) / fps
                            want = float(n - 1)
                        self.pos = want
                    i = min(int(self.pos), n - 1)
                    J = catmull_rom(F[max(i - 1, 0)], F[i], F[min(i + 1, n - 1)], F[min(i + 2, n - 1)], self.pos - i)
                    self.play = i
                play, ahead = self.play, n - 1 - self.play
                text = self.unit_text[play // FPU] if play >= 0 and play // FPU < len(self.unit_text) else '(stand)'
            if J is not None:
                self._set_pose(J)
                self._track(J, dt)
            k += 1
            if k % (TICK_HZ // 4) == 0:
                ms = np.array(self.unit_ms[-50:]) if self.unit_ms else np.zeros(1)
                self.md_stats.content = (
                    f'time {max(play, 0) / fps:.1f} s (frame {play})  \n'
                    f'on screen: *{text}*  \n'
                    f'unit (4 frames = {1000 * FPU / fps:.0f} ms of motion): median {np.median(ms):.1f} ms, '
                    f'max {ms.max():.1f} ms  \n'
                    f'frames made ahead: {ahead}  \n'
                    f'frozen (waiting for frames): {self.frozen_s:.2f} s')
            time.sleep(max(0.0, nxt - time.perf_counter()))


if __name__ == '__main__':
    Demo()
    while True:
        time.sleep(1.0)
