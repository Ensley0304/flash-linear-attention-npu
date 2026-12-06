#if defined(__DAV_C220_CUBE__)
                POOL_MARK(1);
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,0));
                POOL_OBSERVE(MTE2_S,2);POOL_MARK(3);
                GM_ADDR previous=recordBase+
                    (chunk==0 ? slot : (chunk-1)%PcSlots)*RecordBytes+State+
                    (quartet ? valuePart*16*KiB : 0U);
                state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(previous));
                if(!factorPrefetch || chunk==0) {
                    if constexpr (Output) LoadProjectFactor32(nz[QplusL1/2+pb],p[QplusP/2]);
                    LoadProjectFactor32(nz[KplusL1/2+pb],p[KplusP/2]);
                    LoadProjectFactor32(nz[KresL1/2+pb],p[KresP/2]);
                }
                if(quartet) {
                    LoadProjectState128<64>(nz[StateL1/2+sb],state);
                    POOL_OBSERVE(MTE2_S,4);
                    if constexpr (SlotPipeline) {
                        stages.LoadD<64>(nz[KplusL1/2+pb],nz[StateL1/2+sb]);
                        stages.IssueD<64,Output>(d);
                        stages.PreloadKres(nz[KresL1/2+pb]);
                    } else {
                    ProjectState32<false,64,BulkCopy>(nz[KplusL1/2+pb],nz[StateL1/2+sb],
                                             aa,bb,cc[Short0L0C/4],d);
                    }
                } else {
                    LoadProjectState128(nz[StateL1/2+sb],state);
                    POOL_OBSERVE(MTE2_S,4);
                    if constexpr (SlotPipeline) {
                        stages.LoadD<ValueDim>(nz[KplusL1/2+pb],nz[StateL1/2+sb]);
                        stages.IssueD<ValueDim,Output>(d);
                        stages.PreloadKres(nz[KresL1/2+pb]);
                    } else {
                    ProjectState32<false,ValueDim,BulkCopy>(nz[KplusL1/2+pb],nz[StateL1/2+sb],
                                          aa,bb,cc[Short0L0C/4],d);
                    }
                }
                AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(flagOrdinal,1));
                if constexpr (Output) {
                if constexpr (SlotPipeline) {
                    if(quartet) stages.IssueE<64>(nz[QplusL1/2+pb],bank);
                    else stages.IssueE<ValueDim>(nz[QplusL1/2+pb],bank);
                } else {
                if(quartet)
                    ProjectState32<true,64,BulkCopy>(nz[QplusL1/2+pb],nz[StateL1/2+sb],
                                            aa,bb,cc[E0L0C/4+eb],d);
                else
                    ProjectState32<true,ValueDim,BulkCopy>(nz[QplusL1/2+pb],nz[StateL1/2+sb],
                                         aa,bb,cc[E0L0C/4+eb],d);
                }
                }
                // The previous output uses the other E/A/Y bank. S3/S8a(j)
                // have already consumed oldState(j), and S5(j) has not yet
                // overwritten the previous Y bank. Complete O(j-1) while
                // the two AIV lanes and producer finish Ccorr/M-A(j).
                if(Output && LagOutput && chunk>0) {
                    const uint32_t prevBank=bank^1U;
                    const uint32_t prevMb=prevBank*KiB;
                    const uint32_t prevCb=prevBank*4*KiB;
                    const uint32_t prevEb=prevBank*(16*KiB/4);
                    if constexpr (SlotPipeline)
                        stages.IssueOutput<ValueDim>(nz[AL1/2+prevMb],
                            out[((firstToken+(chunk-1)*Chunk)*heads+head)*ValueDim+
                                valuePart*64],heads*ValueDim,prevBank,chunk-1);
                    else AccumulateOutput32<ValueDim>(nz[AL1/2+prevMb],
                        nz[YL1/2+prevCb],aa,bb,cc[E0L0C/4+prevEb],
                        out[((firstToken+(chunk-1)*Chunk)*heads+head)*ValueDim+
                            valuePart*64],heads*ValueDim);
                }
#if defined(KDA_POOL_CAUSAL_TRACE)
                stages.ObserveDE(); // after E and any previous output issued
#endif
                // The producer's solve runs concurrently with S3/S8a/S4;
                // only the M/A load and its later consumers wait for it.
                POOL_MARK(13);
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,1));
                POOL_OBSERVE(MTE2_S,14);
                AscendC::Nd2NzParams small{};
                small.ndNum=1;small.nValue=Chunk;small.dValue=Chunk;
                small.srcDValue=Chunk;small.dstNzNStride=1;
                small.dstNzC0Stride=Chunk;
                AscendC::DataCopy(nz[ML1/2+mb],ma,small);
                if constexpr (Output) AscendC::DataCopy(nz[AL1/2+mb],ma[Chunk*Chunk],small);
                if(quartet) {
                    LoadProjectFactor32<64>(nz[CcorrL1/2+cb],corr);
                    POOL_OBSERVE(MTE2_S,15);
                    if constexpr (SlotPipeline) {
                        stages.LoadY<64>(nz[ML1/2+mb],nz[CcorrL1/2+cb]);
                        stages.IssueY<64,FastConsumer>(nz[YL1/2+cb]);
                        stages.IssueDelta<64>(nz[YL1/2+cb],delta,bank);
                    } else {
                    ComputeY32<64,FastConsumer,BulkCopy>(nz[ML1/2+mb],nz[CcorrL1/2+cb],
                                   nz[YL1/2+cb],aa,bb,cc[Short0L0C/4]);
                    ComputeDelta32<64,BulkCopy>(nz[KresL1/2+pb],nz[YL1/2+cb],aa,bb,
                                       cc[DeltaL0C/4],delta);
                    }
                } else {
                    LoadProjectFactor32(nz[CcorrL1/2+cb],corr);
                    POOL_OBSERVE(MTE2_S,15);
                    if constexpr (SlotPipeline) {
                        stages.LoadY<ValueDim>(nz[ML1/2+mb],nz[CcorrL1/2+cb]);
                        stages.IssueY<ValueDim,FastConsumer>(nz[YL1/2+cb]);
                        stages.IssueDelta<ValueDim>(nz[YL1/2+cb],delta,bank);
                    } else {
                    ComputeY32<ValueDim,FastConsumer,BulkCopy>(nz[ML1/2+mb],nz[CcorrL1/2+cb],
                               nz[YL1/2+cb],aa,bb,cc[Short0L0C/4]);
                    ComputeDelta32<ValueDim,BulkCopy>(nz[KresL1/2+pb],nz[YL1/2+cb],aa,bb,
                                   cc[DeltaL0C/4],delta);
                    }
                }
                if constexpr (LagOutput)
                    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(
                        CubeReadyFlag(flagOrdinal,2));
                if(Output && (!LagOutput || chunk+1==chunks)) {
                    if constexpr (SlotPipeline) {
                        if(quartet) stages.IssueOutput<64>(nz[AL1/2+mb],
                            out[((firstToken+chunk*Chunk)*heads+head)*ValueDim+valuePart*64],
                            heads*ValueDim,bank,chunk);
                        else stages.IssueOutput<ValueDim>(nz[AL1/2+mb],
                            out[((firstToken+chunk*Chunk)*heads+head)*ValueDim],heads*ValueDim,bank,chunk);
                    } else {
                    if(quartet)
                        AccumulateOutput32<64>(nz[AL1/2+mb],nz[YL1/2+cb],aa,bb,
                            cc[E0L0C/4+eb],
                            out[((firstToken+chunk*Chunk)*heads+head)*ValueDim+
                                valuePart*64],heads*ValueDim);
                    else
                        AccumulateOutput32(nz[AL1/2+mb],nz[YL1/2+cb],aa,bb,
                            cc[E0L0C/4+eb],
                            out[((firstToken+chunk*Chunk)*heads+head)*ValueDim],
                            heads*ValueDim);
                    }
                }
                if constexpr (!LagOutput)
                    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(
                        CubeReadyFlag(flagOrdinal,2));
                if(factorPrefetch && chunk+1<chunks) {
                    const uint32_t nextChunk=chunk+1;
                    const uint32_t nextSlot=nextChunk%PcSlots;
                    const uint32_t nextBank=nextChunk&1U;
                    const uint32_t nextPb=nextBank*(PFieldBytes/2);
                    // Quartet producer groups alternate on chunk parity;
                    // each group's AIV owner alternates every two chunks.
                    const uint32_t producerIndex=quartet
                        ? 8*head+4*(nextChunk&1U)+((nextChunk/2)&1U)
                        : 2*head+((head+heads*nextChunk)/ProducerCount&1U);
                    const uint32_t producerAivCount=
                        aivCount;
                    POOL_MARK(24);
                    if constexpr (!Replay) PcWaitEpoch(PcFactorEpochPtr(flagBase,producerAivCount,
                        nextSlot,producerIndex),
                        factorEpochBase+nextChunk/PcSlots+1);
                    POOL_MARK(25);
                    AscendC::GlobalTensor<bfloat16_t> nextP;
                    nextP.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                        Replay ? factorStream+(uint64_t(nextChunk)*heads+head)*PcReplayBytes-24*KiB : recordBase+nextSlot*RecordBytes));
                    if constexpr (Output) LoadProjectFactor32(nz[QplusL1/2+nextPb],nextP[QplusP/2]);
                    LoadProjectFactor32(nz[KplusL1/2+nextPb],nextP[KplusP/2]);
                    LoadProjectFactor32(nz[KresL1/2+nextPb],nextP[KresP/2]);
                    if constexpr (SlotPipeline) stages.PreloadNextKplus(nz[KplusL1/2+nextPb]);
                }
#if defined(KDA_POOL_CAUSAL_TRACE)
                stages.ObserveDeltaOutput();
#endif
                POOL_MARK(26);
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(StateReadyFlag(flagOrdinal));
                POOL_OBSERVE(MTE2_S,27);
#elif defined(__DAV_C220_VEC__)
                POOL_MARK(1);
                if constexpr (!Replay) PcWaitEpoch(PcFactorEpochPtr(flagBase,aivCount,slot,peer),
                    factorEpochBase+chunk/PcSlots+1);
                POOL_MARK(2);
                auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
                auto gamma=ub.GetWithOffset<float>(KeyDim,MetadataUb+bank*2*KiB+128);
                AscendC::DataCopy(betas[lane*16],metadata[lane*16],16);
                AscendC::DataCopy(gamma[lane*64],metadata[32+lane*64],64);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                POOL_OBSERVE(MTE2_S,3);
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(flagOrdinal,0));
                constexpr uint32_t W=WorkUb;
                const uint32_t valueColumns=quartet ? 64U : ValueDim;
                const uint32_t correctionElems=16*valueColumns;
                auto values=ub.GetWithOffset<bfloat16_t>(correctionElems,VUb);
                // V is independent of D. Start its strided GM->UB reads
                // while AIC finishes S3, before waiting for complete D.
                if constexpr (FastConsumer) {
                    for(uint32_t row=0;row<16;++row) {
                        uint64_t source=(uint64_t(firstToken+chunk*Chunk+lane*16+row)*heads+head)*ValueDim+
                                        (quartet ? valuePart*64 : 0U);
                        AscendC::DataCopy(values[row*valueColumns],vGm[source],valueColumns);
                    }
                }
                POOL_MARK(4);
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(flagOrdinal,1));
                auto dLocal=ub.GetWithOffset<float>(correctionElems,W);
                auto work4=ub.GetWithOffset<float>(correctionElems,W+8*KiB);
                auto cOut=ub.GetWithOffset<bfloat16_t>(correctionElems,W+16*KiB);
                auto rowScale4=ub.GetWithOffset<float>(128,
                    W+(quartet ? 12U : 20U)*KiB);
                if constexpr (DBf16) {
                    auto dInput=ub.GetWithOffset<bfloat16_t>(correctionElems,W+WorkSlotBytes);
                    AscendC::DataCopy(dInput,d[lane*correctionElems],correctionElems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                    POOL_OBSERVE(MTE2_S,5);
                    AscendC::Cast(dLocal,dInput,AscendC::RoundMode::CAST_NONE,correctionElems);
                    AscendC::PipeBarrier<PIPE_V>();
                } else AscendC::DataCopy(dLocal,d[lane*correctionElems],correctionElems);
                if constexpr (!FastConsumer) {
                    for(uint32_t row=0;row<16;++row) {
                        uint64_t source=(uint64_t(firstToken+chunk*Chunk+lane*16+row)*heads+head)*ValueDim+
                                        (quartet ? valuePart*64 : 0U);
                        AscendC::DataCopy(values[row*valueColumns],vGm[source],valueColumns);
                    }
                }
                if(quartet)
                    CorrectValues16Batch64(values,dLocal,betas[lane*16],
                                           work4,rowScale4,cOut);
                else
                    CorrectValues16Batch128(values,dLocal,betas[lane*16],
                                            work4,rowScale4,cOut);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                POOL_OBSERVE(V_S,6);
                AscendC::DataCopy(corr[lane*correctionElems],cOut,correctionElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                POOL_MARK(7);POOL_MARK(8);
                if(!Replay && lane==solveOwnerLane)
                    PcWaitEpoch(PcSolveEpochPtr(flagBase,aivCount,slot,peer),
                        solveEpochBase+chunk/PcSlots+1);
                POOL_MARK(9);
                // Ccorr and M/A are both ready. Preserve the local flag
                // counter order: VecReady0 then VecReady1 on both lanes.
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(flagOrdinal,1));
                POOL_MARK(10);
                // The producer only overwrites its factor/score/M-A fields
                // and metadata on slot reuse. For slot j-1, all those GM
                // reads finished in the preceding iteration. Its State GM
                // read into L1 finished before CubeReady1(j); the two
                // projections of j use that L1 copy. S4(j) has also finished
                // its GM store before VecReady1(j), so release slot j-1 here
                // while Cube computes S5-S8b(j), rather than after S7(j).
                if(!Replay && chunk>=1 && chunk-1+PcSlots<chunks) {
                    const uint32_t released=chunk-1;
                    AscendC::WriteGmBypassDCache<int32_t>(
                        PcFreeEpochPtr(flagBase,aivCount,released%PcSlots,
                            quartet ? index : peer),
                        int32_t(freeEpochBase+released/PcSlots+1));
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                }
                POOL_MARK(11);
#if defined(KDA_POOL_CAUSAL_TRACE)
                AscendC::TEventID gammaDone{};
#endif
                POOL_MARK(12);
                if constexpr (EarlyGamma) {
                const uint32_t stateElems=64*(quartet ? 64U : ValueDim);
                auto currentState=ub.GetWithOffset<bfloat16_t>(stateElems,StateUb+bank*16*KiB);
                auto nextState=ub.GetWithOffset<bfloat16_t>(stateElems,StateUb+(bank^1)*16*KiB);
                auto d64=ub.GetWithOffset<float>(stateElems,W);
                auto work7=ub.GetWithOffset<float>(stateElems,W+32*KiB);
                auto rowScale7=ub.GetWithOffset<float>(512,W+64*KiB);
                    if(quartet) PrepareScaledState64<64>(currentState,gamma[lane*64],work7,rowScale7);
                    else PrepareScaledState64(currentState,gamma[lane*64],work7,rowScale7);
#if defined(KDA_POOL_CAUSAL_TRACE)
                    if(pt.active){gammaDone=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_S>();AscendC::SetFlag<AscendC::HardEvent::V_S>(gammaDone);}
#endif
                }
                POOL_MARK(14);
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(flagOrdinal,2));
                POOL_MARK(15);
                const uint32_t stateElems=64*(quartet ? 64U : ValueDim);
                auto currentState=ub.GetWithOffset<bfloat16_t>(stateElems,StateUb+bank*16*KiB);
                auto nextState=ub.GetWithOffset<bfloat16_t>(stateElems,StateUb+(bank^1)*16*KiB);
                auto d64=ub.GetWithOffset<float>(stateElems,W);
                auto work7=ub.GetWithOffset<float>(stateElems,W+32*KiB);
                auto rowScale7=ub.GetWithOffset<float>(512,W+64*KiB);
                if constexpr (DeltaBf16) {
                    auto deltaInput=ub.GetWithOffset<bfloat16_t>(stateElems,W+WorkSlotBytes);
                    AscendC::DataCopy(deltaInput,delta[lane*stateElems],stateElems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                    POOL_OBSERVE(MTE2_S,16);
                    AscendC::Cast(d64,deltaInput,AscendC::RoundMode::CAST_NONE,stateElems);
                    AscendC::PipeBarrier<PIPE_V>();
                } else AscendC::DataCopy(d64,delta[lane*stateElems],stateElems);
                if constexpr (EarlyGamma) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
#if defined(KDA_POOL_CAUSAL_TRACE)
                    if(pt.active){AscendC::WaitFlag<AscendC::HardEvent::V_S>(gammaDone);GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_S>(gammaDone);pt.Mark(13);}
#endif
                    POOL_MARK(17);
                    if(quartet) FinishState64<64>(d64,work7,nextState);
                    else FinishState64(d64,work7,nextState);
                } else {
                if(quartet)
                    UpdateState64<64>(currentState,d64,gamma[lane*64],
                                      work7,rowScale7,nextState);
                else
                    UpdateState64(currentState,d64,gamma[lane*64],
                                  work7,rowScale7,nextState);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                POOL_OBSERVE(V_S,18);POOL_MARK(19);
                AscendC::DataCopy(state[lane*stateElems],nextState,stateElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                POOL_OBSERVE(MTE3_S,20);
                if(!quartet && td->outputFinalState && chunk+1==chunks) {
                    AscendC::Cast(work7,nextState,AscendC::RoundMode::CAST_NONE,8192);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::DataCopy(finalGm[lane*8192],work7,8192);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                }
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(StateReadyFlag(flagOrdinal));
                POOL_MARK(21);
#endif
