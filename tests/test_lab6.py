import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

from app.lab5.store import Denied, Store, execute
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


class HistoryParameterTests(unittest.TestCase):
    def test_bad_cursor_and_limit_are_rejected_before_storage_access(self):
        with TestClient(app) as client, patch('app.lab5.web.store') as store:
            for name, value in (('limit', 0), ('limit', 101), ('before', 0),
                                ('before', MAX_RUN_ID + 1), ('before', 'text')):
                with self.subTest(name=name, value=value):
                    response = client.get('/runs', params={name: value})
                    self.assertEqual(response.status_code, 422)
                    self.assertEqual(response.json()['detail'][0]['loc'], ['query', name])
            store.assert_not_called()


class HistoryDatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        url = os.getenv('LAB6_TEST_DATABASE_URL')
        if not url:
            raise unittest.SkipTest('LAB6_TEST_DATABASE_URL is required for PostgreSQL integration tests')
        schema = 'lab6_test_' + uuid4().hex
        engine = create_engine(url)
        cls.addClassCleanup(engine.dispose)
        with engine.begin() as connection:
            connection.exec_driver_sql(f'CREATE SCHEMA {schema}')
        cls.addClassCleanup(cls.drop_schema, engine, schema)
        cls.database = Store(make_url(url).update_query_dict({'options': f'-csearch_path={schema}'}))
        cls.addClassCleanup(cls.database.engine.dispose)
        cls.database.migrate()
        cls.owner_token = cls.database.provision('owner', 'analyst')
        cls.other_token = cls.database.provision('other', 'analyst')
        cls.admin_token = cls.database.provision('admin', 'admin')
        cls.owner = cls.database.authorize(cls.owner_token, 'test')
        cls.other = cls.database.authorize(cls.other_token, 'test')
        with cls.database.engine.begin() as connection:
            source = connection.exec_driver_sql("""
                INSERT INTO lab_source (code, description, synthetic)
                VALUES ('TEST', 'Synthetic data', true) RETURNING id
                """).scalar_one()
            cls.dataset = execute(connection, """
                INSERT INTO lab_dataset
                    (source_id, kind, filename, file_format, digest, original, source_updated)
                VALUES (:source, 'IN01', 'synthetic.csv', '.csv', repeat('0', 64), :original, DATE '2026-01-01')
                RETURNING id
                """, source=source, original=b'test').scalar_one()

    @staticmethod
    def drop_schema(engine, schema):
        with engine.begin() as connection:
            connection.exec_driver_sql(f'DROP SCHEMA {schema} CASCADE')

    def insert_runs(self, actor, count):
        with self.database.engine.begin() as connection:
            return execute(connection, """
                INSERT INTO lab_run (actor_id, dataset_id, kind, parameters)
                SELECT :actor, :dataset, 'territory', '{}'::jsonb FROM generate_series(1, :count)
                RETURNING id
                """, actor=actor['id'], dataset=self.dataset, count=count).scalars().all()

    def test_history_preserves_default_and_pages_without_repeating_new_rows(self):
        own = sorted(self.insert_runs(self.owner, 102), reverse=True)
        foreign, = self.insert_runs(self.other, 1)
        with TestClient(app) as client, patch('app.lab5.web.store', return_value=self.database):
            def rows(token, **params):
                response = client.get('/runs', params=params, headers={'Authorization': f'Bearer {token}'})
                self.assertEqual(response.status_code, 200, response.text)
                return response.json()

            self.assertEqual(client.get('/runs').status_code, 403)
            first = rows(self.owner_token)
            self.assertEqual([row['id'] for row in first], own[:100])
            self.assertEqual(set(first[0]), {'id', 'kind', 'status', 'created_at', 'finished_at'})
            self.assertEqual([row['id'] for row in rows(self.other_token)], [foreign])
            self.assertEqual([row['id'] for row in rows(self.admin_token, limit=1)], [foreign])
            self.assertEqual([row['id'] for row in rows(self.admin_token, before=foreign, limit=1)], own[:1])

            self.insert_runs(self.owner, 1)
            second = rows(self.owner_token, before=first[-1]['id'], limit=2)
            self.assertEqual([row['id'] for row in second], own[100:])
            self.assertEqual(rows(self.owner_token, before=second[-1]['id']), [])
