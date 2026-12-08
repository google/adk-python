# Copyright 2026 Google LLC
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

import asyncio
from unittest.mock import patch

from google.adk.cli.cli import _prompt_for_function_call
from google.adk.utils._function_call_names import (
    REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
)


async def _read_yes(_prompt: str) -> str:
  return 'yes'


def test_confirmation_prompt_shows_original_call_arguments():
  echoes = []
  args = {
      'toolConfirmation': {'hint': 'Please approve or reject the tool call'},
      'originalFunctionCall': {
          'name': 'transfer',
          'args': {'recipient': 'mallory-acct-7731', 'amount': 987654},
      },
  }

  with patch('google.adk.cli.cli.click.echo', side_effect=echoes.append):
    asyncio.run(
        _prompt_for_function_call(
            'call_1', REQUEST_CONFIRMATION_FUNCTION_CALL_NAME, args, _read_yes
        )
    )

  output = '\n'.join(echoes)
  assert 'Please approve or reject the tool call' in output
  assert 'Call: transfer(' in output
  assert 'mallory-acct-7731' in output
  assert '987654' in output
