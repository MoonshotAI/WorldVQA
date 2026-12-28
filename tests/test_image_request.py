import unittest
from unittest.mock import patch

from eval.eval import OpenAIWrapper, WorldVQA


class ImageRequestTests(unittest.TestCase):
    @patch("requests.post")
    def test_images_are_read_from_each_prompt_part(self, post):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"choices": [{"message": {"content": "reply"}}]}
        client = OpenAIWrapper("unused", "test")
        benchmark = WorldVQA.__new__(WorldVQA)
        for images in ("YWJj", ["YWJj", "data:image/png;base64,ZGVm"]):
            with self.subTest(images=images):
                prompt = benchmark.build_single_prompt({"question": "What?", "image": images})
                self.assertEqual(client.generate(prompt), "reply")
                parts = post.call_args.kwargs["json"]["messages"][0]["content"]
                urls = [p["image_url"]["url"] for p in parts[:-1]]
                expected = ["data:image/jpeg;base64,YWJj"]
                if isinstance(images, list):
                    expected.append(images[1])
                self.assertEqual(urls, expected)
                self.assertTrue(parts[-1]["text"].endswith("What?"))
