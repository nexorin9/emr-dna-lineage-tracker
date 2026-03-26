"""
向量提取模块单元测试
"""

import json
import pickle
import tempfile
import numpy as np
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'python'))

from vectorizer import (
    TfidfVectorizerImpl,
    SentenceEmbeddingVectorizer,
    VectorizerFactory,
    extract_texts,
    load_records
)


class TestTfidfVectorizer:
    """TF-IDF 向量化器测试"""

    @pytest.fixture
    def sample_texts(self):
        return [
            "患者主诉头痛发热三天，伴有咳嗽。",
            "患者主诉头痛发热两天，伴有咽痛。",
            "患者主诉腹痛腹泻一天，伴有呕吐。",
            "体检发现患者体温升高，血压正常。",
            "诊断为上呼吸道感染，给予对症治疗。"
        ]

    def test_fit_transform(self, sample_texts):
        vectorizer = TfidfVectorizerImpl(max_features=100)
        vectors = vectorizer.fit_transform(sample_texts)

        assert vectors.shape[0] == len(sample_texts)
        assert vectors.shape[1] > 0

    def test_transform_without_fit_raises(self, sample_texts):
        vectorizer = TfidfVectorizerImpl()
        with pytest.raises(ValueError, match="not fitted"):
            vectorizer.transform(sample_texts)

    def test_different_texts_produce_different_vectors(self, sample_texts):
        vectorizer = TfidfVectorizerImpl()
        vectors = vectorizer.fit_transform(sample_texts)

        vec1 = vectors[0]
        vec2 = vectors[2]
        assert not np.allclose(vec1, vec2)

    def test_similar_texts_produce_similar_vectors(self):
        # With more documents to build proper vocabulary
        texts = [
            "头痛发热三天伴有咳嗽",
            "头痛发热两天伴有咽痛",
            "腹痛腹泻一天",
            "胸闷气短",
        ]
        vectorizer = TfidfVectorizerImpl()
        vectors = vectorizer.fit_transform(texts)

        similarity = np.dot(vectors[0], vectors[1]) / (
            np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1])
        )
        assert similarity > 0.1, f"Expected similarity > 0.1, got {similarity}"

    def test_save_and_load(self, sample_texts):
        vectorizer = TfidfVectorizerImpl(max_features=50)
        vectors1 = vectorizer.fit_transform(sample_texts)

        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_path = f.name

        try:
            vectorizer.save(temp_path)

            new_vectorizer = TfidfVectorizerImpl()
            new_vectorizer.load(temp_path)

            vectors2 = new_vectorizer.transform(sample_texts)
            assert np.allclose(vectors1, vectors2)
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def test_ngram_range(self, sample_texts):
        vectorizer_unigram = TfidfVectorizerImpl(ngram_range=(1, 1))
        vectorizer_bigram = TfidfVectorizerImpl(ngram_range=(1, 2))

        vectors_uni = vectorizer_unigram.fit_transform(sample_texts)
        vectors_bi = vectorizer_bigram.fit_transform(sample_texts)

        assert vectors_bi.shape[1] >= vectors_uni.shape[1]


class TestVectorizerFactory:
    """向量提取器工厂测试"""

    def test_create_tfidf(self):
        vectorizer = VectorizerFactory.create('tfidf')
        assert isinstance(vectorizer, TfidfVectorizerImpl)

    def test_create_tfidf_alias(self):
        vectorizer = VectorizerFactory.create('tf-idf')
        assert isinstance(vectorizer, TfidfVectorizerImpl)

    def test_create_sentence_bert(self):
        vectorizer = VectorizerFactory.create('sentence-bert')
        assert isinstance(vectorizer, SentenceEmbeddingVectorizer)

    def test_create_sentence_bert_alias(self):
        vectorizer = VectorizerFactory.create('sbert')
        assert isinstance(vectorizer, SentenceEmbeddingVectorizer)

    def test_create_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown vectorization method"):
            VectorizerFactory.create('unknown_method')

    def test_available_methods(self):
        methods = VectorizerFactory.available_methods()
        assert 'tfidf' in methods
        assert 'sentence-bert' in methods
        assert 'sbert' in methods


class TestExtractTexts:
    """文本提取测试"""

    def test_extract_from_list_of_strings(self):
        records = ["文本1", "文本2", "文本3"]
        texts = extract_texts(records)
        assert texts == ["文本1", "文本2", "文本3"]

    def test_extract_from_dict_with_text_field(self):
        records = [
            {'id': '1', 'text': '主诉头痛'},
            {'id': '2', 'text': '主诉发热'}
        ]
        texts = extract_texts(records)
        assert texts == ['主诉头痛', '主诉发热']

    def test_extract_from_dict_with_content_field(self):
        records = [
            {'id': '1', 'content': '主诉头痛'},
            {'id': '2', 'content': '主诉发热'}
        ]
        texts = extract_texts(records)
        assert texts == ['主诉头痛', '主诉发热']

    def test_extract_from_dict_with_chief_complaint_and_diagnosis(self):
        records = [
            {'chief_complaint': '头痛', 'diagnosis': '感冒'},
        ]
        texts = extract_texts(records)
        assert texts == ['头痛 感冒']

    def test_extract_from_mixed_records(self):
        records = [
            {'text': '病历1'},
            '字符串病历',
            {'id': '3', 'note': '备注内容'}
        ]
        texts = extract_texts(records)
        assert len(texts) == 3
        assert '病历1' in texts
        assert '字符串病历' in texts
        assert any('备注内容' in t for t in texts)


class TestLoadRecords:
    """病历加载测试"""

    def test_load_json_list(self, tmp_path):
        data = [
            {'id': '1', 'text': '病历1'},
            {'id': '2', 'text': '病历2'}
        ]
        file_path = tmp_path / 'records.json'
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

        records = load_records(str(file_path))
        assert len(records) == 2
        assert records[0]['id'] == '1'

    def test_load_json_with_records_key(self, tmp_path):
        data = {
            'records': [
                {'id': '1', 'text': '病历1'},
                {'id': '2', 'text': '病历2'}
            ]
        }
        file_path = tmp_path / 'records.json'
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

        records = load_records(str(file_path))
        assert len(records) == 2

    def test_load_txt_file(self, tmp_path):
        file_path = tmp_path / 'records.txt'
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write('病历第一行\n')
            f.write('病历第二行\n')
            f.write('  \n')
            f.write('病历第四行\n')

        records = load_records(str(file_path))
        assert len(records) == 3
        assert records[0]['text'] == '病历第一行'


class TestSentenceEmbeddingVectorizer:
    """句子嵌入向量化测试（需要 sentence-transformers）"""

    @pytest.fixture
    def sample_texts(self):
        return [
            "患者主诉头痛发热三天。",
            "患者主诉头痛发热两天。",
            "今天天气很好。"
        ]

    def test_fit_transform_returns_embeddings(self, sample_texts):
        try:
            vectorizer = SentenceEmbeddingVectorizer(model_name='all-MiniLM-L6-v2')
            vectors = vectorizer.fit_transform(sample_texts)

            assert vectors.shape[0] == len(sample_texts)
            assert vectors.shape[1] == 384
        except ImportError:
            pytest.skip("sentence-transformers not installed")

    def test_similar_texts_have_high_similarity(self, sample_texts):
        try:
            vectorizer = SentenceEmbeddingVectorizer(model_name='all-MiniLM-L6-v2')
            vectors = vectorizer.fit_transform(sample_texts)

            similarity = np.dot(vectors[0], vectors[1]) / (
                np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1])
            )
            assert similarity > 0.7
        except ImportError:
            pytest.skip("sentence-transformers not installed")

    def test_different_texts_have_lower_similarity(self):
        try:
            texts = [
                "患者主诉头痛发热三天。",
                "今天天气很好。"
            ]
            vectorizer = SentenceEmbeddingVectorizer(model_name='all-MiniLM-L6-v2')
            vectors = vectorizer.fit_transform(texts)

            similarity = np.dot(vectors[0], vectors[1]) / (
                np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1])
            )
            assert similarity < 0.9
        except ImportError:
            pytest.skip("sentence-transformers not installed")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
