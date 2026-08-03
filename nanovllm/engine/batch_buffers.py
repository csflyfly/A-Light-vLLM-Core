import torch


def _host_tensor(*shape, dtype):
    return torch.empty(
        *shape,
        dtype=dtype,
        device="cpu",
        pin_memory=torch.cuda.is_available(),
    )


class TargetBatchBuffers:
    def __init__(
        self,
        max_num_seqs: int,
        max_query_len: int,
        max_num_blocks: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
        aux_hidden_size: int = 0,
    ):
        self.max_num_seqs = max_num_seqs
        self.max_query_len = max_query_len
        self.max_num_tokens = max_num_seqs * max_query_len
        self.max_num_blocks = max_num_blocks

        self.input_ids_cpu = _host_tensor(self.max_num_tokens, dtype=torch.int64)
        self.positions_cpu = _host_tensor(self.max_num_tokens, dtype=torch.int64)
        self.slot_mapping_cpu = _host_tensor(
            self.max_num_tokens, dtype=torch.int32
        )
        self.context_lens_cpu = _host_tensor(max_num_seqs, dtype=torch.int32)
        self.block_tables_cpu = _host_tensor(
            max_num_seqs, max_num_blocks, dtype=torch.int32
        )
        self.cu_seqlens_q_cpu = _host_tensor(max_num_seqs + 1, dtype=torch.int32)
        self.cu_seqlens_k_cpu = _host_tensor(max_num_seqs + 1, dtype=torch.int32)
        self.temperatures_cpu = _host_tensor(max_num_seqs, dtype=torch.float32)

        self.input_ids = torch.empty(
            self.max_num_tokens, dtype=torch.int64, device=device
        )
        self.positions = torch.empty(
            self.max_num_tokens, dtype=torch.int64, device=device
        )
        self.slot_mapping = torch.empty(
            self.max_num_tokens, dtype=torch.int32, device=device
        )
        self.context_lens = torch.empty(
            max_num_seqs, dtype=torch.int32, device=device
        )
        self.block_tables = torch.empty(
            max_num_seqs, max_num_blocks, dtype=torch.int32, device=device
        )
        self.cu_seqlens_q = torch.empty(
            max_num_seqs + 1, dtype=torch.int32, device=device
        )
        self.cu_seqlens_k = torch.empty(
            max_num_seqs + 1, dtype=torch.int32, device=device
        )
        self.decode_cu_seqlens_q = torch.arange(
            max_num_seqs + 1, dtype=torch.int32, device=device
        )
        self.temperatures = torch.empty(
            max_num_seqs, dtype=torch.float32, device=device
        )
        self.hidden_states = torch.empty(
            self.max_num_tokens, hidden_size, dtype=dtype, device=device
        )
        self.aux_hidden_states = (
            torch.empty(
                self.max_num_tokens,
                aux_hidden_size,
                dtype=dtype,
                device=device,
            )
            if aux_hidden_size
            else None
        )

    def prepare_decode(self, seqs, padded_num_seqs: int, block_size: int):
        actual_num_seqs = len(seqs)
        self.input_ids_cpu[:padded_num_seqs].zero_()
        self.positions_cpu[:padded_num_seqs].zero_()
        self.slot_mapping_cpu[:padded_num_seqs].fill_(-1)
        self.context_lens_cpu[:padded_num_seqs].fill_(1)
        self.block_tables_cpu[:padded_num_seqs].zero_()

        for index, seq in enumerate(seqs):
            self.input_ids_cpu[index] = seq.last_token
            self.positions_cpu[index] = len(seq) - 1
            self.context_lens_cpu[index] = len(seq)
            self.slot_mapping_cpu[index] = (
                seq.block_table[-1] * block_size
                + seq.last_block_num_tokens
                - 1
            )
            self._write_block_table(index, seq.block_table)

        self._copy_common(padded_num_seqs, padded_num_seqs)
        self.context_lens[:padded_num_seqs].copy_(
            self.context_lens_cpu[:padded_num_seqs], non_blocking=True
        )
        return (
            self.input_ids[:padded_num_seqs],
            self.positions[:padded_num_seqs],
            actual_num_seqs,
        )

    def prepare_uniform_verify(
        self,
        seqs,
        padded_num_seqs: int,
        query_len: int,
        block_size: int,
    ):
        padded_num_tokens = padded_num_seqs * query_len
        actual_num_tokens = len(seqs) * query_len
        self.input_ids_cpu[:padded_num_tokens].zero_()
        self.positions_cpu[:padded_num_tokens].zero_()
        self.slot_mapping_cpu[:padded_num_tokens].fill_(-1)
        self.block_tables_cpu[:padded_num_seqs].zero_()
        self.cu_seqlens_q_cpu[0] = 0
        self.cu_seqlens_k_cpu[0] = 0
        self.context_lens_cpu[:padded_num_seqs].fill_(query_len)

        for index in range(padded_num_seqs):
            row_start = index * query_len
            row_end = row_start + query_len
            self.cu_seqlens_q_cpu[index + 1] = row_end
            if index < len(seqs):
                seq = seqs[index]
                start = seq.num_cached_tokens
                tokens = [seq.last_token] + seq.spec_token_ids
                if len(tokens) != query_len:
                    raise ValueError("uniform verification requires equal query lengths")
                self.input_ids_cpu[row_start:row_end] = torch.tensor(tokens)
                self.positions_cpu[row_start:row_end] = torch.arange(
                    start, start + query_len
                )
                for offset in range(query_len):
                    position = start + offset
                    block_id = seq.block_table[position // block_size]
                    self.slot_mapping_cpu[row_start + offset] = (
                        block_id * block_size + position % block_size
                    )
                sequence_len = start + query_len
                self._write_block_table(index, seq.block_table)
            else:
                self.positions_cpu[row_start:row_end] = torch.arange(query_len)
                sequence_len = query_len
            self.cu_seqlens_k_cpu[index + 1] = (
                self.cu_seqlens_k_cpu[index] + sequence_len
            )
            self.context_lens_cpu[index] = sequence_len

        self._copy_common(padded_num_tokens, padded_num_seqs)
        self.cu_seqlens_q[: padded_num_seqs + 1].copy_(
            self.cu_seqlens_q_cpu[: padded_num_seqs + 1], non_blocking=True
        )
        self.cu_seqlens_k[: padded_num_seqs + 1].copy_(
            self.cu_seqlens_k_cpu[: padded_num_seqs + 1], non_blocking=True
        )
        self.context_lens[:padded_num_seqs].copy_(
            self.context_lens_cpu[:padded_num_seqs], non_blocking=True
        )
        return (
            self.input_ids[:padded_num_tokens],
            self.positions[:padded_num_tokens],
            actual_num_tokens,
        )

    def prepare_temperatures(self, seqs):
        for index, seq in enumerate(seqs):
            self.temperatures_cpu[index] = seq.temperature
        self.temperatures[: len(seqs)].copy_(
            self.temperatures_cpu[: len(seqs)], non_blocking=True
        )
        return self.temperatures[: len(seqs)]

    def prepare_capture(
        self,
        padded_num_seqs: int,
        query_len: int,
        is_verify: bool,
    ):
        num_tokens = padded_num_seqs * query_len
        self.input_ids[:num_tokens].zero_()
        self.positions[:num_tokens].zero_()
        self.slot_mapping[:num_tokens].fill_(-1)
        self.block_tables[:padded_num_seqs].zero_()
        if is_verify:
            self.cu_seqlens_q[: padded_num_seqs + 1].copy_(
                torch.arange(
                    0,
                    num_tokens + 1,
                    query_len,
                    dtype=torch.int32,
                    device=self.input_ids.device,
                )
            )
            self.cu_seqlens_k[: padded_num_seqs + 1].copy_(
                self.cu_seqlens_q[: padded_num_seqs + 1]
            )
            self.context_lens[:padded_num_seqs].fill_(query_len)
            for row in range(padded_num_seqs):
                start = row * query_len
                self.positions[start : start + query_len] = torch.arange(
                    query_len, device=self.input_ids.device
                )
        else:
            self.context_lens[:padded_num_seqs].fill_(1)
        return self.input_ids[:num_tokens], self.positions[:num_tokens]

    def _copy_common(self, num_tokens: int, num_seqs: int):
        self.input_ids[:num_tokens].copy_(
            self.input_ids_cpu[:num_tokens], non_blocking=True
        )
        self.positions[:num_tokens].copy_(
            self.positions_cpu[:num_tokens], non_blocking=True
        )
        self.slot_mapping[:num_tokens].copy_(
            self.slot_mapping_cpu[:num_tokens], non_blocking=True
        )
        self.block_tables[:num_seqs].copy_(
            self.block_tables_cpu[:num_seqs], non_blocking=True
        )

    def _write_block_table(self, row: int, block_table: list[int]):
        if len(block_table) > self.max_num_blocks:
            raise ValueError("block table exceeds persistent buffer capacity")
        if block_table:
            self.block_tables_cpu[row, : len(block_table)] = torch.tensor(
                block_table, dtype=torch.int32
            )


class Eagle3BatchBuffers:
    def __init__(
        self,
        max_num_seqs: int,
        max_speculative_tokens: int,
        max_num_blocks: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.max_num_seqs = max_num_seqs
        self.max_first_pass_tokens = max_speculative_tokens + 1
        self.max_num_blocks = max_num_blocks

        self.decode_input_ids_cpu = _host_tensor(
            max_num_seqs, dtype=torch.int64
        )
        self.decode_positions_cpu = _host_tensor(
            max_num_seqs, dtype=torch.int64
        )
        self.decode_slots_cpu = _host_tensor(max_num_seqs, dtype=torch.int32)
        self.decode_context_lens_cpu = _host_tensor(
            max_num_seqs, dtype=torch.int32
        )
        self.block_tables_cpu = _host_tensor(
            max_num_seqs, max_num_blocks, dtype=torch.int32
        )

        self.decode_input_ids = torch.empty(
            max_num_seqs, dtype=torch.int64, device=device
        )
        self.decode_positions = torch.empty(
            max_num_seqs, dtype=torch.int64, device=device
        )
        self.decode_slots = torch.empty(
            max_num_seqs, dtype=torch.int32, device=device
        )
        self.decode_context_lens = torch.empty(
            max_num_seqs, dtype=torch.int32, device=device
        )
        self.decode_cu_seqlens_q = torch.arange(
            max_num_seqs + 1, dtype=torch.int32, device=device
        )
        self.block_tables = torch.empty(
            max_num_seqs, max_num_blocks, dtype=torch.int32, device=device
        )
        self.decode_hidden_inputs = torch.empty(
            max_num_seqs, hidden_size, dtype=dtype, device=device
        )
        self.decode_outputs = torch.empty_like(self.decode_hidden_inputs)

        first_tokens = self.max_first_pass_tokens
        self.first_input_ids = torch.empty(
            first_tokens, dtype=torch.int64, device=device
        )
        self.first_positions = torch.empty(
            first_tokens, dtype=torch.int64, device=device
        )
        self.first_slots = torch.empty(
            first_tokens, dtype=torch.int32, device=device
        )
        self.first_hidden_inputs = torch.empty(
            first_tokens, hidden_size * 3, dtype=dtype, device=device
        )
        self.first_outputs = torch.empty(
            first_tokens, hidden_size, dtype=dtype, device=device
        )
        self.first_cu_q = torch.empty(2, dtype=torch.int32, device=device)
        self.first_cu_k = torch.empty(2, dtype=torch.int32, device=device)
        self.first_seq_lens = torch.empty(1, dtype=torch.int32, device=device)

    def prepare_decode(
        self,
        seqs,
        active_indices,
        token_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        last_positions,
        step: int,
        padded_num_seqs: int,
        block_size: int,
    ):
        actual_num_seqs = len(active_indices)
        self.decode_input_ids[:padded_num_seqs].zero_()
        self.decode_hidden_inputs[:padded_num_seqs].zero_()
        self.decode_input_ids[:actual_num_seqs].copy_(token_ids)
        self.decode_hidden_inputs[:actual_num_seqs].copy_(hidden_states)

        self.decode_positions_cpu[:padded_num_seqs].zero_()
        self.decode_slots_cpu[:padded_num_seqs].fill_(-1)
        self.decode_context_lens_cpu[:padded_num_seqs].fill_(1)
        self.block_tables_cpu[:padded_num_seqs].zero_()
        for active_offset, index in enumerate(active_indices):
            position = last_positions[active_offset] + step
            seq = seqs[index]
            block_id = seq.block_table[position // block_size]
            self.decode_positions_cpu[active_offset] = position
            self.decode_slots_cpu[active_offset] = (
                block_id * block_size + position % block_size
            )
            self.decode_context_lens_cpu[active_offset] = position + 1
            self._write_block_table(active_offset, seq.block_table)

        self.decode_positions[:padded_num_seqs].copy_(
            self.decode_positions_cpu[:padded_num_seqs], non_blocking=True
        )
        self.decode_slots[:padded_num_seqs].copy_(
            self.decode_slots_cpu[:padded_num_seqs], non_blocking=True
        )
        self.decode_context_lens[:padded_num_seqs].copy_(
            self.decode_context_lens_cpu[:padded_num_seqs], non_blocking=True
        )
        self.block_tables[:padded_num_seqs].copy_(
            self.block_tables_cpu[:padded_num_seqs], non_blocking=True
        )

    def prepare_first_pass(self, batch):
        num_tokens = batch.input_ids.numel()
        if num_tokens > self.max_first_pass_tokens:
            raise ValueError("first-pass input exceeds persistent buffer capacity")
        if batch.hidden_states.size(-1) != self.first_hidden_inputs.size(-1):
            raise ValueError("unexpected EAGLE3 first-pass hidden-state width")
        self.first_input_ids[:num_tokens].copy_(batch.input_ids)
        self.first_positions[:num_tokens].copy_(batch.positions)
        self.first_hidden_inputs[:num_tokens].copy_(batch.hidden_states)
        self.first_slots[:num_tokens].copy_(batch.slot_mapping)
        self.first_cu_q.copy_(batch.cu_seqlens_q)
        self.first_cu_k.copy_(batch.cu_seqlens_k)
        self.first_seq_lens.copy_(batch.seq_lens)
        self.block_tables[:1].zero_()
        self.block_tables[:1, : batch.block_tables.size(1)].copy_(
            batch.block_tables
        )

    def prepare_decode_capture(self, padded_num_seqs: int):
        self.decode_input_ids[:padded_num_seqs].zero_()
        self.decode_positions[:padded_num_seqs].zero_()
        self.decode_slots[:padded_num_seqs].fill_(-1)
        self.decode_context_lens[:padded_num_seqs].fill_(1)
        self.block_tables[:padded_num_seqs].zero_()
        self.decode_hidden_inputs[:padded_num_seqs].zero_()

    def prepare_first_pass_capture(self, num_tokens: int):
        self.first_input_ids[:num_tokens].zero_()
        self.first_positions[:num_tokens].copy_(
            torch.arange(num_tokens, device=self.first_input_ids.device)
        )
        self.first_slots[:num_tokens].fill_(-1)
        self.first_hidden_inputs[:num_tokens].zero_()
        self.first_cu_q.copy_(
            torch.tensor(
                [0, num_tokens],
                dtype=torch.int32,
                device=self.first_input_ids.device,
            )
        )
        self.first_cu_k.copy_(self.first_cu_q)
        self.first_seq_lens.fill_(num_tokens)
        self.block_tables[:1].zero_()

    def _write_block_table(self, row: int, block_table: list[int]):
        if len(block_table) > self.max_num_blocks:
            raise ValueError("block table exceeds persistent buffer capacity")
        if block_table:
            self.block_tables_cpu[row, : len(block_table)] = torch.tensor(
                block_table, dtype=torch.int32
            )
