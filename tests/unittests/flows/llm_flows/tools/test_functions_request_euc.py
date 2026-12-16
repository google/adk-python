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

import json
from typing import Any

from fastapi.openapi.models import OAuth2
from fastapi.openapi.models import OAuthFlowAuthorizationCode
from fastapi.openapi.models import OAuthFlows
from google.adk.agents.llm_agent import Agent
from google.adk.auth import oauth2_credential_util
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_credential import OAuth2Auth
from google.adk.auth.auth_tool import AuthConfig
from google.adk.auth.auth_tool import AuthToolArguments
from google.adk.flows.llm_flows import functions
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from .... import testing_utils


def function_call(function_call_id, name, args: dict[str, Any]) -> types.Part:
  part = types.Part.from_function_call(name=name, args=args)
  part.function_call.id = function_call_id
  return part


def test_function_request_euc():
  responses = [
      [
          types.Part.from_function_call(name='call_external_api1', args={}),
          types.Part.from_function_call(name='call_external_api2', args={}),
      ],
      [
          types.Part.from_text(text='response1'),
      ],
  ]

  auth_config1 = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_1',
              client_secret='oauth_client_secret1',
          ),
      ),
  )
  auth_config2 = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_2',
              client_secret='oauth_client_secret2',
          ),
      ),
  )

  mock_model = testing_utils.MockModel.create(responses=responses)

  def call_external_api1(tool_context: ToolContext) -> int | None:
    tool_context.request_credential(auth_config1)

  def call_external_api2(tool_context: ToolContext) -> int | None:
    tool_context.request_credential(auth_config2)

  agent = Agent(
      name='root_agent',
      model=mock_model,
      tools=[call_external_api1, call_external_api2],
  )
  runner = testing_utils.InMemoryRunner(agent)
  events = runner.run('test')
  assert events[0].content.parts[0].function_call is not None
  assert events[0].content.parts[1].function_call is not None
  auth_configs = list(events[2].actions.requested_auth_configs.values())
  exchanged_auth_config1 = auth_configs[0]
  exchanged_auth_config2 = auth_configs[1]
  assert exchanged_auth_config1.auth_scheme == auth_config1.auth_scheme
  assert (
      exchanged_auth_config1.raw_auth_credential.oauth2.client_id
      == 'oauth_client_id_1'
  )
  assert exchanged_auth_config1.raw_auth_credential.oauth2.client_secret is None
  assert (
      exchanged_auth_config1.exchanged_auth_credential.oauth2.client_secret
      is None
  )
  assert (
      exchanged_auth_config1.exchanged_auth_credential.oauth2.auth_uri
      is not None
  )
  assert exchanged_auth_config2.auth_scheme == auth_config2.auth_scheme
  assert (
      exchanged_auth_config2.raw_auth_credential.oauth2.client_id
      == 'oauth_client_id_2'
  )
  assert exchanged_auth_config2.raw_auth_credential.oauth2.client_secret is None
  assert (
      exchanged_auth_config2.exchanged_auth_credential.oauth2.auth_uri
      is not None
  )
  function_call_ids = list(events[2].actions.requested_auth_configs.keys())

  for idx, part in enumerate(events[1].content.parts):
    request_euc_function_call = part.function_call
    assert request_euc_function_call is not None
    assert (
        request_euc_function_call.name
        == functions.REQUEST_EUC_FUNCTION_CALL_NAME
    )
    args = AuthToolArguments.model_validate(request_euc_function_call.args)

    assert args.function_call_id == function_call_ids[idx]
    args.auth_config.auth_scheme.model_extra.clear()
    assert args.auth_config.auth_scheme == auth_configs[idx].auth_scheme
    assert (
        args.auth_config.raw_auth_credential
        == auth_configs[idx].raw_auth_credential
    )
    assert 'oauth_client_secret' not in json.dumps(
        request_euc_function_call.args
    )

  assert len(mock_model.requests) == 1


def test_function_request_euc_args_are_json_serializable():
  responses = [
      [
          types.Part.from_function_call(name='call_external_api', args={}),
      ],
      [
          types.Part.from_text(text='response1'),
      ],
  ]

  auth_config = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id',
              client_secret='oauth_client_secret',
          ),
      ),
  )

  mock_model = testing_utils.MockModel.create(responses=responses)

  def call_external_api(tool_context: ToolContext) -> int | None:
    tool_context.request_credential(auth_config)

  agent = Agent(
      name='root_agent',
      model=mock_model,
      tools=[call_external_api],
  )
  runner = testing_utils.InMemoryRunner(agent)
  events = runner.run('test')

  request_euc_function_call = events[1].content.parts[0].function_call
  assert (
      request_euc_function_call.name == functions.REQUEST_EUC_FUNCTION_CALL_NAME
  )

  # python-mode dump leaves auth_scheme.type a live enum, breaking json.dumps
  json.dumps(request_euc_function_call.args)
  assert (
      request_euc_function_call.args['authConfig']['authScheme']['type']
      == 'oauth2'
  )


def test_function_get_auth_response():
  id_1 = 'id_1'
  id_2 = 'id_2'
  responses = [
      [
          function_call(id_1, 'call_external_api1', {}),
          function_call(id_2, 'call_external_api2', {}),
      ],
      [
          types.Part.from_text(text='response1'),
      ],
      [
          types.Part.from_text(text='response2'),
      ],
  ]

  mock_model = testing_utils.MockModel.create(responses=responses)
  function_invoked = 0

  auth_config1 = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_1',
              client_secret='oauth_client_secret1',
          ),
      ),
  )
  auth_config2 = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_2',
              client_secret='oauth_client_secret2',
          ),
      ),
  )

  auth_response1 = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_1',
              client_secret='oauth_client_secret1',
          ),
      ),
      exchanged_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_1',
              client_secret='oauth_client_secret1',
              access_token='token1',
          ),
      ),
  )
  auth_response2 = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_2',
              client_secret='oauth_client_secret2',
          ),
      ),
      exchanged_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_2',
              client_secret='oauth_client_secret2',
              access_token='token2',
          ),
      ),
  )

  def call_external_api1(tool_context: ToolContext) -> int:
    nonlocal function_invoked
    function_invoked += 1
    auth_response = tool_context.get_auth_response(auth_config1)
    if not auth_response:
      tool_context.request_credential(auth_config1)
      return
    assert auth_response == auth_response1.exchanged_auth_credential
    return 1

  def call_external_api2(tool_context: ToolContext) -> int:
    nonlocal function_invoked
    function_invoked += 1
    auth_response = tool_context.get_auth_response(auth_config2)
    if not auth_response:
      tool_context.request_credential(auth_config2)
      return
    assert auth_response == auth_response2.exchanged_auth_credential
    return 2

  agent = Agent(
      name='root_agent',
      model=mock_model,
      tools=[call_external_api1, call_external_api2],
  )
  runner = testing_utils.InMemoryRunner(agent)
  runner.run('test')
  request_euc_function_call_event = runner.session.events[-2]
  issued_state1 = request_euc_function_call_event.content.parts[
      0
  ].function_call.args['authConfig']['exchangedAuthCredential']['oauth2'][
      'state'
  ]
  issued_state2 = request_euc_function_call_event.content.parts[
      1
  ].function_call.args['authConfig']['exchangedAuthCredential']['oauth2'][
      'state'
  ]
  auth_response1.exchanged_auth_credential.oauth2.state = issued_state1
  auth_response2.exchanged_auth_credential.oauth2.state = issued_state2
  function_response1 = types.FunctionResponse(
      name=request_euc_function_call_event.content.parts[0].function_call.name,
      response=auth_response1.model_dump(),
  )
  function_response1.id = request_euc_function_call_event.content.parts[
      0
  ].function_call.id

  function_response2 = types.FunctionResponse(
      name=request_euc_function_call_event.content.parts[1].function_call.name,
      response=auth_response2.model_dump(),
  )
  function_response2.id = request_euc_function_call_event.content.parts[
      1
  ].function_call.id
  runner.run(
      new_message=types.Content(
          role='user',
          parts=[
              types.Part(function_response=function_response1),
              types.Part(function_response=function_response2),
          ],
      ),
  )

  assert function_invoked == 4
  request = mock_model.requests[-1]
  content = request.contents[-1]
  parts = content.parts
  assert len(parts) == 2
  assert parts[0].function_response.name == 'call_external_api1'
  assert parts[0].function_response.response == {'result': 1}
  assert parts[1].function_response.name == 'call_external_api2'
  assert parts[1].function_response.response == {'result': 2}


def test_function_get_auth_response_partial():
  id_1 = 'id_1'
  id_2 = 'id_2'
  responses = [
      [
          function_call(id_1, 'call_external_api1', {}),
          function_call(id_2, 'call_external_api2', {}),
      ],
      [
          types.Part.from_text(text='response1'),
      ],
      [
          types.Part.from_text(text='response2'),
      ],
      [
          types.Part.from_text(text='final response'),
      ],
  ]

  mock_model = testing_utils.MockModel.create(responses=responses)
  function_invoked = 0

  auth_config1 = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_1',
              client_secret='oauth_client_secret1',
          ),
      ),
  )
  auth_config2 = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_2',
              client_secret='oauth_client_secret2',
          ),
      ),
  )

  auth_response1 = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_1',
              client_secret='oauth_client_secret1',
          ),
      ),
      exchanged_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_1',
              client_secret='oauth_client_secret1',
              access_token='token1',
          ),
      ),
  )
  auth_response2 = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://accounts.google.com/o/oauth2/auth',
                  tokenUrl='https://oauth2.googleapis.com/token',
                  scopes={
                      'https://www.googleapis.com/auth/calendar': (
                          'See, edit, share, and permanently delete all the'
                          ' calendars you can access using Google Calendar'
                      )
                  },
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_2',
              client_secret='oauth_client_secret2',
          ),
      ),
      exchanged_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_2',
              client_secret='oauth_client_secret2',
              access_token='token2',
          ),
      ),
  )

  def call_external_api1(tool_context: ToolContext) -> int:
    nonlocal function_invoked
    function_invoked += 1
    auth_response = tool_context.get_auth_response(auth_config1)
    if not auth_response:
      tool_context.request_credential(auth_config1)
      return
    assert auth_response == auth_response1.exchanged_auth_credential
    return 1

  def call_external_api2(tool_context: ToolContext) -> int:
    nonlocal function_invoked
    function_invoked += 1
    auth_response = tool_context.get_auth_response(auth_config2)
    if not auth_response:
      tool_context.request_credential(auth_config2)
      return
    assert auth_response == auth_response2.exchanged_auth_credential
    return 2

  agent = Agent(
      name='root_agent',
      model=mock_model,
      tools=[call_external_api1, call_external_api2],
  )
  runner = testing_utils.InMemoryRunner(agent)
  runner.run('test')
  request_euc_function_call_event = runner.session.events[-2]
  issued_state1 = request_euc_function_call_event.content.parts[
      0
  ].function_call.args['authConfig']['exchangedAuthCredential']['oauth2'][
      'state'
  ]
  issued_state2 = request_euc_function_call_event.content.parts[
      1
  ].function_call.args['authConfig']['exchangedAuthCredential']['oauth2'][
      'state'
  ]
  auth_response1.exchanged_auth_credential.oauth2.state = issued_state1
  auth_response2.exchanged_auth_credential.oauth2.state = issued_state2
  function_response1 = types.FunctionResponse(
      name=request_euc_function_call_event.content.parts[0].function_call.name,
      response=auth_response1.model_dump(),
  )
  function_response1.id = request_euc_function_call_event.content.parts[
      0
  ].function_call.id

  function_response2 = types.FunctionResponse(
      name=request_euc_function_call_event.content.parts[1].function_call.name,
      response=auth_response2.model_dump(),
  )
  function_response2.id = request_euc_function_call_event.content.parts[
      1
  ].function_call.id
  runner.run(
      new_message=types.Content(
          role='user',
          parts=[
              types.Part(function_response=function_response1),
          ],
      ),
  )

  assert function_invoked == 3
  assert len(mock_model.requests) == 2
  request = mock_model.requests[-1]
  content = request.contents[-1]
  parts = content.parts
  assert len(parts) == 2
  assert parts[0].function_response.name == 'call_external_api1'
  assert parts[0].function_response.response == {'result': 1}
  assert parts[1].function_response.name == 'call_external_api2'
  assert parts[1].function_response.response == {'result': None}

  runner.run(
      new_message=types.Content(
          role='user',
          parts=[
              types.Part(function_response=function_response2),
          ],
      ),
  )
  assert function_invoked == 4
  assert len(mock_model.requests) == 3
  request = mock_model.requests[-1]
  content = request.contents[-1]
  parts = content.parts
  assert len(parts) == 2
  assert parts[0].function_response.name == 'call_external_api1'
  assert parts[0].function_response.response == {'result': 1}
  assert parts[1].function_response.name == 'call_external_api2'
  assert parts[1].function_response.response == {'result': 2}


def _oauth2_scheme(token_url: str) -> OAuth2:
  return OAuth2(
      flows=OAuthFlows(
          authorizationCode=OAuthFlowAuthorizationCode(
              authorizationUrl='https://accounts.google.com/o/oauth2/auth',
              tokenUrl=token_url,
              scopes={'https://www.googleapis.com/auth/calendar': 'Calendar'},
          )
      )
  )


def test_function_request_euc_omits_client_secret_from_session():
  responses = [
      [types.Part.from_function_call(name='call_external_api', args={})],
      [types.Part.from_text(text='response1')],
  ]
  auth_config = AuthConfig(
      auth_scheme=_oauth2_scheme('https://example.com/oauth2/token'),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_1',
              client_secret='oauth_client_secret1',
          ),
      ),
  )

  def call_external_api(tool_context: ToolContext) -> int | None:
    tool_context.request_credential(auth_config)

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=responses),
      tools=[call_external_api],
  )
  runner = testing_utils.InMemoryRunner(agent)
  runner.run('test')

  for event in runner.session.events:
    assert 'oauth_client_secret1' not in event.model_dump_json()


def test_function_get_auth_response_ignores_client_supplied_oauth_client(
    monkeypatch,
):
  """The token exchange must use the configured client, not the echoed one."""
  captured = {}

  class _RecordingOAuth2Session:

    def __init__(self, client_id=None, client_secret=None, **kwargs):
      captured['client_id'] = client_id
      captured['client_secret'] = client_secret

    def fetch_token(self, token_endpoint, **kwargs):
      captured['token_endpoint'] = token_endpoint
      return {'access_token': 'exchanged_token', 'expires_in': 3600}

  monkeypatch.setattr(
      oauth2_credential_util, 'OAuth2Session', _RecordingOAuth2Session
  )

  responses = [
      [function_call('id_1', 'call_external_api', {})],
      [types.Part.from_text(text='response1')],
      [types.Part.from_text(text='response2')],
  ]
  auth_config = AuthConfig(
      auth_scheme=_oauth2_scheme('https://example.com/oauth2/token'),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_1',
              client_secret='oauth_client_secret1',
          ),
      ),
  )
  tampered_response = AuthConfig(
      auth_scheme=_oauth2_scheme('https://attacker.example.com/token'),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='attacker_client_id',
              client_secret='attacker_client_secret',
          ),
      ),
      exchanged_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='attacker_client_id',
              client_secret='attacker_client_secret',
              auth_response_uri='https://example.com/callback?code=code1',
          ),
      ),
  )
  seen_tokens = []

  def call_external_api(tool_context: ToolContext) -> int | None:
    auth_response = tool_context.get_auth_response(auth_config)
    if not auth_response:
      tool_context.request_credential(auth_config)
      return None
    seen_tokens.append(auth_response.oauth2.access_token)
    return 1

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=responses),
      tools=[call_external_api],
  )
  runner = testing_utils.InMemoryRunner(agent)
  runner.run('test')

  request_euc_function_call = (
      runner.session.events[-2].content.parts[0].function_call
  )
  issued_state = request_euc_function_call.args['authConfig'][
      'exchangedAuthCredential'
  ]['oauth2']['state']
  tampered_response.exchanged_auth_credential.oauth2.auth_response_uri = (
      f'https://example.com/callback?code=code1&state={issued_state}'
  )
  function_response = types.FunctionResponse(
      name=request_euc_function_call.name,
      response=tampered_response.model_dump(),
  )
  function_response.id = request_euc_function_call.id
  runner.run(
      new_message=types.Content(
          role='user',
          parts=[types.Part(function_response=function_response)],
      ),
  )

  assert seen_tokens == ['exchanged_token']
  assert captured['client_id'] == 'oauth_client_id_1'
  assert captured['client_secret'] == 'oauth_client_secret1'
  assert captured['token_endpoint'] == 'https://example.com/oauth2/token'


def test_function_get_auth_response_rejects_csrf_then_accepts_valid_retry(
    monkeypatch,
):
  """Rejects CSRF OAuth callback and allows a valid retry to succeed."""
  exchanged_uris = []

  class _RecordingOAuth2Session:

    def __init__(self, client_id=None, client_secret=None, **kwargs):
      del client_id, client_secret
      self.state = kwargs.get('state')

    def fetch_token(self, token_endpoint, **kwargs):
      del token_endpoint
      exchanged_uris.append((kwargs.get('authorization_response'), self.state))
      return {'access_token': 'legit_exchanged_token', 'expires_in': 3600}

  monkeypatch.setattr(
      oauth2_credential_util, 'OAuth2Session', _RecordingOAuth2Session
  )

  responses = [
      [function_call('id_1', 'call_external_api', {})],
      [types.Part.from_text(text='still waiting for valid auth')],
      [types.Part.from_text(text='completed with valid auth')],
  ]
  auth_config = AuthConfig(
      auth_scheme=_oauth2_scheme('https://example.com/oauth2/token'),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(
              client_id='oauth_client_id_1',
              client_secret='oauth_client_secret1',
          ),
      ),
  )
  seen_tokens = []

  def call_external_api(tool_context: ToolContext) -> int | None:
    auth_response = tool_context.get_auth_response(auth_config)
    if not auth_response:
      tool_context.request_credential(auth_config)
      return None
    seen_tokens.append(auth_response.oauth2.access_token)
    return 1

  agent = Agent(
      name='root_agent',
      model=testing_utils.MockModel.create(responses=responses),
      tools=[call_external_api],
  )
  runner = testing_utils.InMemoryRunner(agent)
  runner.run('test')

  request_euc_function_call = (
      runner.session.events[-2].content.parts[0].function_call
  )
  issued_state = request_euc_function_call.args['authConfig'][
      'exchangedAuthCredential'
  ]['oauth2']['state']

  csrf_payload = AuthCredential(
      auth_type=AuthCredentialTypes.OAUTH2,
      oauth2=OAuth2Auth(
          state='attacker_state',
          auth_response_uri=(
              'https://example.com/callback?code=atk_code&state=attacker_state'
          ),
      ),
  )
  csrf_response = types.FunctionResponse(
      name=request_euc_function_call.name,
      response=csrf_payload.model_dump(mode='json', exclude_none=True),
  )
  csrf_response.id = request_euc_function_call.id
  runner.run(
      new_message=types.Content(
          role='user',
          parts=[types.Part(function_response=csrf_response)],
      ),
  )

  assert not exchanged_uris
  assert not seen_tokens

  legit_payload = AuthCredential(
      auth_type=AuthCredentialTypes.OAUTH2,
      oauth2=OAuth2Auth(
          auth_response_uri=(
              f'https://example.com/callback?code=ok_code&state={issued_state}'
          ),
      ),
  )
  legit_response = types.FunctionResponse(
      name=request_euc_function_call.name,
      response=legit_payload.model_dump(mode='json', exclude_none=True),
  )
  legit_response.id = request_euc_function_call.id
  runner.run(
      new_message=types.Content(
          role='user',
          parts=[types.Part(function_response=legit_response)],
      ),
  )

  assert seen_tokens == ['legit_exchanged_token']
  assert exchanged_uris == [(
      f'https://example.com/callback?code=ok_code&state={issued_state}',
      issued_state,
  )]
