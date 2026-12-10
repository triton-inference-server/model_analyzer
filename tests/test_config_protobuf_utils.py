#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Copyright 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

from tritonclient.grpc.model_config_pb2 import ModelConfig

from model_analyzer.config.input.config_command_profile import ConfigCommandProfile
from model_analyzer.config.input.objects.config_protobuf_utils import (
    is_protobuf_field_repeated,
)


class TestConfigProtobufUtils(unittest.TestCase):
    """
    Guards against protobuf releases that drop FieldDescriptor.label
    (protobuf 7.x) or that predate FieldDescriptor.is_repeated (< 6.31).
    """

    def test_repeated_field(self):
        fields = ModelConfig.DESCRIPTOR.fields_by_name
        self.assertTrue(is_protobuf_field_repeated(fields["input"]))
        self.assertTrue(is_protobuf_field_repeated(fields["instance_group"]))

    def test_non_repeated_field(self):
        fields = ModelConfig.DESCRIPTOR.fields_by_name
        self.assertFalse(is_protobuf_field_repeated(fields["name"]))
        self.assertFalse(is_protobuf_field_repeated(fields["max_batch_size"]))

    def test_profile_config_schema_builds(self):
        # Builds the full ModelConfig schema; this is the call that crashed at
        # import time of model_analyzer.analyzer under protobuf 7.x.
        ConfigCommandProfile()


if __name__ == "__main__":
    unittest.main()
