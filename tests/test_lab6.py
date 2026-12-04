import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.lab5.store import Denied
from app.lab5.web import MAX_RUN_ID, app


class RunIdTests(unittest.TestCase):
    def test_bad_ids_are_rejected_before_storage_access(self):
        routes = (
            ('GET', '', {}),
            ('GET', '/view', {}),
            ('POST', '/comments', {'json': {'body': 'Проверка'}}),
            ('GET', '/export/csv', {}),
        )
        with TestClient(app) as client, patch('app.lab5.web.store') as store:
            for value in ('0', '-1', '1.5', 'text', str(MAX_RUN_ID + 1)):
                for method, suffix, kwargs in routes:
                    with self.subTest(value=value, method=method, suffix=suffix):
                        response = client.request(method, f'/runs/{value}{suffix}', **kwargs)
                        self.assertEqual(response.status_code, 422)
                        self.assertEqual(response.json()['detail'][0]['loc'], ['path', 'run_id'])
            store.assert_not_called()

    def test_both_valid_bounds_reach_the_run_lookup(self):
        with TestClient(app) as client, patch('app.lab5.web.store') as store:
            database = store.return_value
            actor = {'id': 42, 'role': 'analyst'}
            database.authorize.return_value = actor
            database.read_run.side_effect = Denied('Запуск недоступен')
            for value in (1, MAX_RUN_ID):
                with self.subTest(value=value):
                    response = client.get(f'/runs/{value}')
                    self.assertEqual(response.status_code, 403)
                    database.read_run.assert_called_with(actor, value)
