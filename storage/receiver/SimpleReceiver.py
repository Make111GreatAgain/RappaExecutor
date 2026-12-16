"""
    NOTE: SimpleReceiver
    Receiver的主要功能是，收集来自节点（包括自己）的数据块，按照既定规则存在本地，并记录相关索引
"""
import os
import threading
from multiprocessing import Process, Queue, Manager
from typing import List

from config.config import BHExecutionNodeGlobalConfig, STORE_METHOD_ENUM
from paradigm.channel import Channel
from paradigm.replicate import ReplicatePackage
from paradigm.storage import StoredChunk, ErasureCodeChunk, ReplicateChunk, ErasureCodeChunks, ErasureCodeRecoverError
from utils.cryptography.commitment.kzg.kzg_commitment import KZGProof
from utils.cryptography.commitment.merkle.merkle_root import MerkleProof
from utils.cryptography.hash.hasher import HashFunction
from utils.function.func import get_project_root
from logger.logger import logWriter as log

class SimpleReceiver:
    def __init__(self, channel: Channel):
        self.use_hdfs = BHExecutionNodeGlobalConfig.STORE_METHOD == STORE_METHOD_ENUM.HDFS
        storage_path = BHExecutionNodeGlobalConfig.STORAGE_PATH
        if not self.use_hdfs:
            storage_path = os.path.join(get_project_root(), storage_path)
        self.storage_path = storage_path
        log.write_log("INFO", "Init Storage Receiver from config, storage_path: {}".format(self.storage_path))
        # self.store_chunks: dict = {} # 存储 chunk，通过 slot_hash作为 key
        # self.store_chunk_channel = store_chunk_channel # 通过这一通道传递要存储的 slot
        self.channel = channel


    def _store_chunk(self, sign, slot, slot_hash, row_index, chunk_to_store: ReplicateChunk):
        new_store_chunk_item = StoredChunk(
            storage_path=self.storage_path,
            sign=sign,
            slot=slot,
            slot_hash=slot_hash,
            row_index=row_index,
            chunk_to_store=chunk_to_store,
            use_hdfs=self.use_hdfs,
        )
        data_bytes = chunk_to_store.bytes()
        new_store_chunk_item.store(data_bytes)
        self.channel.update_store_chunk(slot_hash=slot_hash, new_store_chunk_item=new_store_chunk_item, row_index=row_index)
    def _load_chunk(self, slot_hash, row_index)->ErasureCodeChunk:
        # 读取根据 slot_hash来读取
        if not self.channel.store_chunks.get(slot_hash):
            raise ValueError("{} Chunk does not store in this node!!!".format(slot_hash))
        # slot_chunks = self.channel.store_chunks[slot_hash]
        if not self.channel.store_chunks[slot_hash].get(row_index):
            raise ValueError("{} Chunk does not store {} chunk in this node!!!".format(slot_hash, row_index))
        store_chunk_item: StoredChunk = self.channel.store_chunks[slot_hash][row_index]
        chunk = store_chunk_item.load()
        ec_chunk = ErasureCodeChunk(chunk, store_chunk_item.col_index)
        return ec_chunk
    def _load_row_chunks(self, slot_hash)->List[ErasureCodeChunk]:
        # 读取根据 slot_hash来读取
        chunks = []
        if not self.channel.store_chunks.get(slot_hash):
            raise ValueError("{} Chunk does not store in this node!!!".format(slot_hash))
        # slot_chunks = dict(self.channel.store_chunks[slot_hash])
        for row_index, store_chunk_item in self.channel.store_chunks[slot_hash].items():
            chunk = store_chunk_item.load()
            ec_chunk = ErasureCodeChunk(bytes(chunk), int(store_chunk_item.col_index))
            chunks.append(ec_chunk)
        print(len(chunks))
        return chunks
    def _store_standard_chunk(self, replicate_package: ReplicatePackage):
        method = replicate_package.store_method
        try:
            self._store_chunk(
                sign=replicate_package.sign,
                slot=replicate_package.slot,
                slot_hash=replicate_package.slot_hash,
                row_index=replicate_package.row_index,
                chunk_to_store=replicate_package.chunks[0],
            )
        except Exception as error:
            if method != STORE_METHOD_ENUM.HDFS:
                raise
            self.channel.to_storager_record_channel.put(str(error))
            return

        if method == STORE_METHOD_ENUM.HDFS:
            self.channel.to_storager_record_channel.put(None)
        log.write_log(
            "STORAGE",
            f"Store slot {replicate_package.slot_hash} chunk {replicate_package.row_index} in {method.name.lower()}...",
        )

    def process_chunks_to_store(self):
        while True:
            if self.channel.to_receiver_chunk_store_channel.empty():
                continue
            try:
                replicate_package: ReplicatePackage = self.channel.to_receiver_chunk_store_channel.get(timeout=0.01)
                method = replicate_package.store_method
                if method in (STORE_METHOD_ENUM.LOCAL, STORE_METHOD_ENUM.HDFS):
                    self._store_standard_chunk(replicate_package)
            except Exception as e:
                raise RuntimeError(e)
    def process_chunks_to_load_test(self):
        while True:
            if self.channel.test_collect_pass_receiver_channel.empty():
                continue
            try:
                item = self.channel.test_collect_pass_receiver_channel.get(timeout=0.01)
                slot, output, nb_row = item[0], item[1], item[2]
                local_chunks = []
                for row_index in range(nb_row):
                    chunk_to_load: ErasureCodeChunk = self._load_chunk(slot_hash=slot.hash, row_index=row_index)
                    local_chunks.append(chunk_to_load)
                self.channel.test_collect_pass_grpc_channel.put((slot, output, local_chunks)) # 传递给grpc
            except Exception as e:
                raise RuntimeError(e)
    # def process_chunks_to_load(self):
    #     while True:
    #         if self.channel.collect_pass_receiver_channel.empty():
    #             continue
    #         try:
    #             item = self.channel.collect_pass_receiver_channel.get(timeout=0.01)
    #             slot_hashs, mission = item[0], item[1]
    #             print(slot_hashs, mission)
    #             # connect = self.channel.get_connect_channel(mission)
    #             result = []
    #             for slot_hash in slot_hashs:
    #                 ec_chunks = self.process_chunk_to_load_without_row_index(slot_hash)
    #                 result.extend(ec_chunks)
    #             self.channel.collect_connect_channel.put(result) # 传递给grpc
    #         except Exception as e:
    #             raise RuntimeError(e)
    def start(self):
        # processes = [
        #     # Process(target=self.process_chunks_to_load),
        #     # Process(target=self.process_chunks_to_load_test),
        #     Process(target=self.process_chunks_to_store)
        # ]
        # for process in processes:
        #     process.start()
        # for process in processes:
        #     process.join()
        thread = threading.Thread(target=self.process_chunks_to_store)
        thread.start()
