"""CPU checks for the opt-in floater filters and aligned cameras; no model weights required."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from plyfile import PlyData
from unittest.mock import patch

from inference import load_config, main, parse_args
from src.models.models.rasterization import GaussianSplatRenderer, sim3_align_poses
from src.utils.point_filter import free_space_mask


def rotation(x, y, z):
    """Proper rotation matrix from an axis-angle vector."""
    return torch.linalg.matrix_exp(torch.tensor([[0., -z, y], [z, 0., -x], [-y, x, 0.]]))


def zeroed_renderer(**settings):
    """Real decoder with zero raw parameters, so Gaussian centers are the plain depth unprojection."""
    renderer = GaussianSplatRenderer(**settings).eval()
    with torch.no_grad():
        for parameter in renderer.parameters():
            parameter.zero_()
        renderer.decoder.gs_head[-1].bias[0] = 1  # unit quaternions
    return renderer


def render(renderer, views, geometry):
    batch, _, _, height, width = views['img'].shape
    with torch.inference_mode():
        return renderer(views, geometry, lambda start, end:
                        torch.zeros(batch, end - start, 128, height, width))


class PointFilterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def scene(self):
        """Three 84x56 images with identity cameras, and a config pointing at placeholder weights."""
        images = self.root / 'scene/images'
        images.mkdir(parents=True)
        names = ('000', '001', '002')
        for name in names:
            Image.new('RGB', (84, 56)).save(images / f'{name}.png')
        intrinsics = [[100, 0, 42], [0, 100, 28], [0, 0, 1]]
        (self.root / 'scene/prior_camera.json').write_text(json.dumps(dict(
            extrinsics=[dict(camera_id=n, matrix=np.eye(4).tolist()) for n in names],
            intrinsics=[dict(camera_id=n, matrix=intrinsics) for n in names])))
        weights = self.root / 'placeholder.safetensors'
        weights.touch()
        cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / 'configs/inference.yaml')
        cfg.wrapper.SplatAnything_pretrained = cfg.wrapper.worldmirror2_pretrained = str(weights)
        OmegaConf.save(cfg, self.root / 'config.yaml')
        return ['--config_path', str(self.root / 'config.yaml'), '--input_path', str(self.root / 'scene'),
                '--output_path', str(self.root / 'out')]

    def test_free_space_mask_drops_points_other_views_see_through(self):
        intrinsics = torch.tensor([[5., 0, 2], [0, 5, 2], [0, 0, 1]]).repeat(1, 2, 1, 1)
        poses = torch.eye(4).repeat(1, 2, 1, 1)
        poses[0, 1, 0, 3] = 1  # the second camera sits one unit right of the first; both look down +z
        depth = torch.full((1, 2, 5, 5), 10.)  # both views see a wall at z = 10
        # On the wall; 2% in front (within tolerance); a floater both views see through; a floater
        # outside the second view's frame; behind the wall (occluded); behind both cameras, where
        # dividing by its negative depth would mirror it into both frames.
        points = torch.tensor([[[0.5, 0, 10], [0.5, 0, 9.8], [0.4, 0, 5], [-2, 0, 5],
                                [0.5, 0, 20], [0.5, 0, -10]]])
        for views, expected in [(1, [True, True, False, False, True, True]),
                                (2, [True, True, False, True, True, True])]:
            with self.subTest(min_views=views):
                keep = free_space_mask(points, depth, poses, intrinsics, min_views=views)
                self.assertEqual(keep[0].tolist(), expected)
        # A point on a thin object survives when it lands one pixel beside the object in the other view.
        depth[..., 2] = 5
        point = torch.tensor([[[0., 0, 5]]])
        self.assertTrue(free_space_mask(point, depth, poses, intrinsics, min_views=1)[0, 0])
        self.assertFalse(free_space_mask(point, depth, poses, intrinsics, min_views=1, kernel_size=1)[0, 0])

    def test_free_space_filter_reaches_points_and_gaussians(self):
        depth = torch.ones(1, 2, 4, 4, 1)
        depth[0, 0, 1, 2] = 0.5  # in front of the surface the co-located second view sees
        geometry = dict(depth=depth, camera_poses=torch.eye(4).repeat(1, 2, 1, 1),
                        camera_intrs=torch.eye(3).repeat(1, 2, 1, 1))
        views = dict(img=torch.ones(1, 2, 3, 4, 4))
        # Matching pixels of the two views merge into 16 voxels; the floater adds a 17th.
        for setting, points, gaussians in [(None, 32, 17), (1, 31, 16)]:
            with self.subTest(filter_free_space=setting):
                out = render(zeroed_renderer(max_scale_pct=None, voxel_size=0.00001,
                                             filter_free_space=setting), views, geometry)
                self.assertEqual(len(out['points_ply_means'][0]), points)
                self.assertEqual(len(out['splats']['means'][0]), gaussians)

    def test_confidence_and_depth_mask_filters(self):
        conf = (18 - torch.arange(18.)).reshape(1, 1, 3, 6)  # pixel 0 is the most confident
        logits = torch.tensor([2., 2, 2, -2, -2, -2]).repeat(1, 1, 3, 1)  # the mask keeps the left half
        geometry = dict(depth=torch.ones(1, 1, 3, 6, 1), depth_conf=conf, depth_mask_logits=logits,
                        camera_poses=torch.eye(4).reshape(1, 1, 4, 4),
                        camera_intrs=torch.eye(3).reshape(1, 1, 3, 3))
        views = dict(img=torch.ones(1, 1, 3, 3, 6))
        cases = [(dict(), list(range(18))), (dict(filter_conf_pct=0), list(range(18))),
                 (dict(filter_conf_pct=50), list(range(9))),
                 (dict(filter_depth_mask=True), [0, 1, 2, 6, 7, 8, 12, 13, 14]),
                 (dict(filter_conf_pct=50, filter_depth_mask=True), [0, 1, 2, 6, 7, 8])]
        for settings, kept in cases:
            with self.subTest(settings=settings):
                out = render(zeroed_renderer(spacing_target=1, max_scale_pct=None, voxel_size=0.001,
                                             **settings), views, geometry)
                means = out['points_ply_means'][0]  # unit depth and focal: pixel (u, v) -> (u, v, 1)
                self.assertEqual((means[:, 1] * 6 + means[:, 0]).round().long().tolist(), kept)
                self.assertEqual(len(out['splats']['means'][0]), len(kept))

    def test_camera_alignment_recovers_a_similarity(self):
        predicted = torch.eye(4).repeat(1, 4, 1, 1)
        for index, (center, angles) in enumerate([((0, 0, 0), (0, 0, 0)), ((1, 0, 0), (0.1, 0, 0.3)),
                                                  ((0, 2, 0), (0, 0.2, 0.6)), ((0, 0, 3), (0.3, 0, 0.9))]):
            predicted[0, index, :3, :3] = rotation(*angles)
            predicted[0, index, :3, 3] = torch.tensor(center, dtype=torch.float)
        turn, scale, shift = rotation(0.7, -0.2, 0.4), 2.5, torch.tensor([1., -2., 3.])
        supplied = predicted.clone()
        supplied[..., :3, :3] = turn @ predicted[..., :3, :3]
        supplied[..., :3, 3] = scale * predicted[..., :3, 3] @ turn.T + shift
        torch.testing.assert_close(sim3_align_poses(predicted, supplied), supplied, atol=1e-5, rtol=1e-5)
        # Zero-baseline supplied cameras (one shared center) keep scale 1 and center on that point.
        supplied[..., :3, 3] = shift
        aligned = sim3_align_poses(predicted, supplied)
        torch.testing.assert_close(aligned[..., :3, :3], supplied[..., :3, :3], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(aligned[0, :, :3, 3].mean(0), shift)
        # Contradictory orientations whose closest orthogonal fit is a reflection still give rotations.
        flipped = torch.eye(4).repeat(1, 3, 1, 1)
        flipped[0, 0, :3, :3] = torch.diag(torch.tensor([1., -1, -1]))
        flipped[0, 1, :3, :3] = torch.diag(torch.tensor([-1., 1, -1]))
        rotations = sim3_align_poses(torch.eye(4).repeat(1, 3, 1, 1), flipped)[..., :3, :3]
        torch.testing.assert_close(torch.det(rotations), torch.ones(1, 3))

    def test_aligned_cameras_unproject_with_the_geometry_cameras(self):
        predicted = torch.eye(4).repeat(1, 2, 1, 1)
        predicted[0, 1, 0, 3] = 1
        supplied = predicted.clone()  # the same rig turned 90 degrees about z, doubled and shifted
        supplied[..., :3, :3] = torch.tensor([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        supplied[0, :, :3, 3] = torch.tensor([[5., 0, 0], [5, 2, 0]])
        views = dict(img=torch.ones(1, 2, 3, 2, 2), camera_poses=supplied,
                     camera_intrs=torch.diag(torch.tensor([2., 2, 1])).repeat(1, 2, 1, 1))
        geometry = dict(depth=torch.ones(1, 2, 2, 2, 1), camera_poses=predicted,
                        camera_intrs=torch.eye(3).repeat(1, 2, 1, 1))
        settings = dict(use_gt_camera=True, spacing_target=1, max_scale_pct=None, voxel_size=0.001)
        out = render(zeroed_renderer(aligned_cameras=True, **settings), views, geometry)
        # Depth 1 doubles to the supplied scale; with the predicted unit focals the spacing is 2, so
        # GSN halves everything: pixel (u, v) of camera c lands at (2.5 - v, u + c, 1).
        expected = torch.tensor([[2.5, 0, 1], [2.5, 1, 1], [1.5, 0, 1], [1.5, 1, 1],
                                 [2.5, 1, 1], [2.5, 2, 1], [1.5, 1, 1], [1.5, 2, 1]])
        torch.testing.assert_close(out['points_ply_means'][0], expected)
        torch.testing.assert_close(out['export_camera_intrs'], geometry['camera_intrs'])
        # Default pose mode keeps unprojecting with the supplied cameras: focal 2 gives depth 2.
        default = render(zeroed_renderer(**settings), views, geometry)
        torch.testing.assert_close(default['points_ply_means'][0][:, 2], torch.full((8,), 2.))

    def test_filter_options_are_validated(self):
        args = parse_args(['--input_path', '.', '--filter_conf_pct', '20', '--filter_free_space', '2'])
        self.assertEqual((args.filter_conf_pct, args.filter_free_space), (20, 2))
        for extra in (['--filter_conf_pct', '100'], ['--filter_conf_pct', '-1'], ['--filter_free_space', '0']):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit):
                parse_args(['--input_path', '.', *extra])

    def test_flying_point_flag_enables_the_yaml_filter(self):
        argv = self.scene()
        self.assertFalse(load_config(parse_args(argv)).wrapper.model.filter_flying_points_infer)
        cfg = load_config(parse_args([*argv, '--filter_flying_points']))
        self.assertTrue(cfg.wrapper.model.filter_flying_points_infer)

    def test_aligned_cameras_require_pose_mode(self):
        argv = [*self.scene(), '--aligned_cameras']
        with self.assertRaisesRegex(ValueError, 'pose'):
            load_config(parse_args(argv))  # the supplied YAML selects RGB mode
        self.assertTrue(load_config(parse_args([*argv, '--mode', 'pose'])).wrapper.enable_cond)

    def test_filter_flags_reach_the_model_and_exports(self):
        argv = [*self.scene(), '--resolution', '28', '28', '--device', 'cpu', '--no_depth_rgb']

        class Teacher(torch.nn.Module):
            def forward(self, views, cond_flags):
                batch, count, _, height, width = views['img'].shape
                mask = torch.ones(batch, count, height, width)
                mask[..., :height // 2, :] = -1  # the depth mask rejects the top half
                return dict(depth=torch.ones(batch, count, height, width, 1),
                            depth_conf=torch.arange(1., width + 1).expand(batch, count, height, width),
                            depth_mask_logits=mask, camera_poses=torch.eye(4).repeat(batch, count, 1, 1),
                            camera_intrs=torch.eye(3).repeat(batch, count, 1, 1))

        class Student(torch.nn.Module):
            def __init__(self, enable_cond, gs_voxel_size, **settings):
                super().__init__()
                self.renderer = zeroed_renderer(voxel_size=gs_voxel_size, **settings)

            def forward(self, views, geometry, cond_flags):
                return render(self.renderer, views, geometry)

        filters = ['--filter_conf_pct', '25', '--filter_depth_mask', '--filter_free_space', '2',
                   '--filter_flying_points']
        # Confidence rises with the column: 25% drops 7 of 28 columns; the mask drops the top half.
        cases = [([], 3 * 28 * 28, dict(filter_conf_pct=None, filter_depth_mask=False,
                                         filter_free_space=None, aligned_cameras=False)),
                 (filters, 3 * 14 * 21, dict(filter_conf_pct=25, filter_depth_mask=True,
                                             filter_free_space=2, filter_flying_points_infer=True)),
                 (['--mode', 'pose', '--aligned_cameras'], 3 * 28 * 28,
                  dict(use_gt_camera=True, aligned_cameras=True))]
        for extra, points, settings in cases:
            with self.subTest(extra=extra), \
                 patch('src.models.models.gaussian_worldmirror.GaussianWorldMirror',
                       side_effect=Student) as student, \
                 patch('src.models.models.geometry_worldmirror.GeometryWorldMirror', return_value=Teacher()), \
                 patch('src.utils.checkpoints.load_model_weights'), contextlib.redirect_stdout(io.StringIO()):
                main([*argv, *extra])
                self.assertEqual(len(PlyData.read(self.root / 'out/scene/points.ply')['vertex']), points)
                self.assertLessEqual(settings.items(), student.call_args.kwargs.items())


if __name__ == '__main__':
    unittest.main()
