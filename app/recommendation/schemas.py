"""Kontrak HTTP modul rekomendasi (rencana-rekomendasi.md 5.1).

Layanan ini tanpa status: Nest mengirim katalog tenant, kurasi, dan statistik pesanan,
lalu layanan hanya menyusun peringkat.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Surface = Literal['keranjang', 'menu', 'chat', 'chat_tambahan', 'kasir']
Role = Literal['utama', 'minuman', 'pendamping', 'sambal', 'penutup', 'paket', 'lainnya']
MealTime = Literal['pagi', 'siang', 'sore', 'malam']
Source = Literal['kurasi', 'pembelian_bersama', 'kategori', 'terlaris', 'andalan']

RECOMMENDER_VERSION = 'rec-v1'


class CatalogItem(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    categoryId: str = Field(min_length=1, max_length=64)
    role: Role
    available: bool
    featured: bool = False
    # 0-1 di antara menu tenant; None bila belum ada data HPP.
    marginPercentile: float | None = Field(default=None, ge=0, le=1)
    popularity: dict[MealTime, float] = Field(default_factory=dict)


class CoPurchasePair(BaseModel):
    a: str
    b: str
    cooc: int = Field(ge=0)
    lift: float = Field(ge=0)


class CoPurchase(BaseModel):
    active: bool = False
    pairs: list[CoPurchasePair] = Field(default_factory=list, max_length=5000)


class RecommendRequest(BaseModel):
    tenantId: str = Field(min_length=1, max_length=64)
    surface: Surface
    limit: int = Field(default=3, ge=1, le=10)
    mealTime: MealTime
    cart: list[str] = Field(default_factory=list, max_length=50)
    anchor: str | None = None
    catalog: list[CatalogItem] = Field(max_length=5000)
    companions: dict[str, list[str]] = Field(default_factory=dict)
    coPurchase: CoPurchase = Field(default_factory=CoPurchase)
    # Dimatikan hanya untuk evaluasi offline (membandingkan varian); Nest tidak mengirimnya.
    useCategoryRules: bool = True


class RecommendedItem(BaseModel):
    menuItemId: str
    source: Source
    # Menu di keranjang/acuan yang menjadi alasan ("Cocok dengan ...").
    anchor: str | None = None
    score: float


class RecommendResponse(BaseModel):
    items: list[RecommendedItem]
    version: str = RECOMMENDER_VERSION
