package com.example.driverguardian.ui.insights

import com.example.driverguardian.data.repository.DriverGuardianRepository
import com.example.driverguardian.data.repository.RepositoryResult
import com.example.driverguardian.domain.model.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class DriverInsightsViewModelTest {
    private val dispatcher = StandardTestDispatcher()
    @Before fun setUp() = Dispatchers.setMain(dispatcher)
    @After fun tearDown() = Dispatchers.resetMain()

    @Test fun loadsOnlyEventsReturnedForOwnedSessionsAndPreservesNullMetrics() = runTest(dispatcher) {
        val sessions = listOf(trip(1), trip(2))
        val event = event(20, 2)
        val repository = InsightsFake(
            sessions = RepositoryResult.Success(sessions),
            events = mapOf(1 to RepositoryResult.Success(emptyList()), 2 to RepositoryResult.Success(listOf(event))),
        )
        val viewModel = DriverInsightsViewModel(repository)
        viewModel.load(driverId = 9)
        advanceUntilIdle()

        assertEquals(listOf(9), repository.requestedDriverIds)
        assertEquals(listOf(1, 2), repository.requestedSessionIds)
        assertEquals(listOf(event), viewModel.uiState.value.events)
        assertEquals(null, viewModel.uiState.value.events.single().confidence)
        assertEquals(null, viewModel.uiState.value.events.single().earValue)
        assertEquals(InsightsLoadState.Success, viewModel.uiState.value.loadState)
    }

    @Test fun emptyAndErrorAreExplicitAndRotationStyleReloadIsIdempotent() = runTest(dispatcher) {
        val emptyRepository = InsightsFake(RepositoryResult.Success(emptyList()))
        val viewModel = DriverInsightsViewModel(emptyRepository)
        viewModel.load(9)
        advanceUntilIdle()
        assertTrue(viewModel.uiState.value.loadState is InsightsLoadState.Empty)
        viewModel.load(9)
        advanceUntilIdle()
        assertEquals(1, emptyRepository.requestedDriverIds.size)

        val failed = DriverInsightsViewModel(InsightsFake(RepositoryResult.Error("offline")))
        failed.load(9)
        advanceUntilIdle()
        assertEquals(InsightsLoadState.Error("offline"), failed.uiState.value.loadState)
    }

    @Test fun missingDriverIsExplicitAndNeverLoadsAllSessions() = runTest(dispatcher) {
        val repository = InsightsFake(RepositoryResult.Success(listOf(trip(1))))
        val viewModel = DriverInsightsViewModel(repository)

        viewModel.load(null, force = true)
        advanceUntilIdle()

        assertTrue(viewModel.uiState.value.loadState is InsightsLoadState.Empty)
        assertTrue(repository.requestedDriverIds.isEmpty())
    }

    private fun trip(id: Int) = TripSession(
        id, 9, "Lan", 3, null, "51A", null, null,
        "2026-10-25T10:00:00", "2026-10-25T11:00:00", 3600, 1, null, "COMPLETED", "SYNCED"
    )

    private fun event(id: Int, sessionId: Int) = DrowsinessEvent(
        id, sessionId, "2026-10-25T10:30:00", "DANGER", 2,
        null, null, "N", "SYNCED", null, null, null, null,
    )
}

private class InsightsFake(
    private val sessions: RepositoryResult<List<TripSession>>,
    private val events: Map<Int, RepositoryResult<List<DrowsinessEvent>>> = emptyMap(),
) : DriverGuardianRepository {
    val requestedDriverIds = mutableListOf<Int?>()
    val requestedSessionIds = mutableListOf<Int>()
    override suspend fun getSessions(driverId: Int?, status: String?, limit: Int?): RepositoryResult<List<TripSession>> {
        requestedDriverIds += driverId
        return sessions
    }
    override suspend fun getSessionEvents(sessionId: Int): RepositoryResult<List<DrowsinessEvent>> {
        requestedSessionIds += sessionId
        return events[sessionId] ?: RepositoryResult.Success(emptyList())
    }
    override suspend fun getSession(sessionId: Int) = RepositoryResult.Error("unused")
    override suspend fun getDrivers() = RepositoryResult.Success(emptyList<Driver>())
    override suspend fun getVehicles() = RepositoryResult.Success(emptyList<Vehicle>())
    override suspend fun getActiveModelVersion() = RepositoryResult.Error("unused")
    override suspend fun createSession(driverId: Int, vehicleId: Int, modelVersionId: Int) = RepositoryResult.Error("unused")
    override suspend fun completeSession(sessionId: Int) = RepositoryResult.Error("unused")
    override suspend fun acknowledgeEvent(eventId: Int) = RepositoryResult.Error("unused")
    override suspend fun createVehicle(plateNumber: String, vehicleName: String, vehicleType: String, deviceCode: String?) = RepositoryResult.Error("unused")
    override suspend fun updateVehicle(vehicleId: Int, plateNumber: String?, vehicleName: String?, vehicleType: String?, deviceCode: String?) = RepositoryResult.Error("unused")
    override suspend fun createEvent(sessionId: Int, driverState: String, alertLevel: Int, confidence: Double?, durationMs: Int?) = RepositoryResult.Error("unused")
}

