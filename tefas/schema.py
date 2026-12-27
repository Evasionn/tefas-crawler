"""Schema validation"""

from marshmallow import Schema, fields, EXCLUDE, pre_load, post_load


# BIST money market, BIST committed purchases and sales, real estate and venture capital
# investments. TEFAS added these with the 2026 API.
UNNAMED_ASSET_KEYS = ("bpp", "btaa", "btas", "gyy", "gsyy")


class InfoSchema(Schema):
    date = fields.Date(data_key="tarih", allow_none=True)
    price = fields.Float(data_key="fiyat", allow_none=True)
    code = fields.String(data_key="fonKodu", allow_none=True)
    title = fields.String(data_key="fonUnvan", allow_none=True)
    market_cap = fields.Float(data_key="portfoyBuyukluk", allow_none=True)
    number_of_shares = fields.Float(data_key="tedPaySayisi", allow_none=True)
    number_of_investors = fields.Float(data_key="kisiSayisi", allow_none=True)

    # pylint: disable=no-self-use
    # pylint: disable=unused-argument
    @post_load
    def post_load_hool(self, output_data, **kwargs):
        # Fill missing fields with default None
        output_data = {f: output_data.setdefault(f) for f in self.fields}
        return output_data

    # pylint: enable=no-self-use
    # pylint: enable=unused-argument

    class Meta:
        unknown = EXCLUDE


class BreakdownSchema(Schema):
    code = fields.String(data_key="fonKodu", allow_none=True)
    date = fields.Date(data_key="tarih", allow_none=True)
    bank_bills = fields.Float(data_key="bb", allow_none=True)  # Banka Bonosu
    exchange_traded_fund = fields.Float(data_key="byf", allow_none=True)  # BYF Katılma Payları
    other = fields.Float(data_key="d", allow_none=True)  # Diğer
    fx_payable_bills = fields.Float(data_key="db", allow_none=True)  # Döviz Ödemeli Bono
    government_bond = fields.Float(data_key="dt", allow_none=True)  # Devlet Tahvili
    foreign_currency_bills = fields.Float(data_key="dot", allow_none=True)  # Dövize Ödemeli Tahvil
    eurobonds = fields.Float(data_key="eut", allow_none=True)  # Eurobonds
    commercial_paper = fields.Float(data_key="fb", allow_none=True)  # Finansman Bonosu
    fund_participation_certificate = fields.Float(data_key="fkb", allow_none=True)  # Fon Katılma Belgesi
    real_estate_certificate = fields.Float(data_key="gas", allow_none=True)  # Gayrimenkul Sertifikası
    venture_capital_investment_fund_participation = fields.Float(data_key="gsykb", allow_none=True)  # Girişim Sermayesi Yatırım Fon Katılma Payları
    real_estate_investment_fund_participation = fields.Float(data_key="gykb", allow_none=True)  # Gayrimenkul Yatırım Fon Katılma Payları
    treasury_bill = fields.Float(data_key="hb", allow_none=True)  # Hazine Bonosu
    stock = fields.Float(data_key="hs", allow_none=True)  # Hisse Senedi
    government_bonds_and_bills_fx = fields.Float(data_key="kba", allow_none=True)  # Kamu Dış Borçlanma Araçları
    participation_account = fields.Float(data_key="kh", allow_none=True)  # Katılma Hesabı
    participation_account_au = fields.Float(data_key="khau", allow_none=True)  # Katılma Hesabı Altın
    participation_account_d = fields.Float(data_key="khd", allow_none=True)  # Katılma Hesabı Döviz
    participation_account_tl = fields.Float(data_key="khtl", allow_none=True)  # Katılma Hesabı Türk Lirası
    government_lease_certificates = fields.Float(data_key="kks", allow_none=True)  # Kamu Kira Sertifikaları
    government_lease_certificates_d = fields.Float(data_key="kksd", allow_none=True)  # Kamu Kira Sertifikaları Döviz
    government_lease_certificates_tl = fields.Float(data_key="kkstl", allow_none=True)  # Kamu Kira Sertifikaları Türk Lirası
    government_lease_certificates_foreign = fields.Float(data_key="kksyd", allow_none=True)  # Kamu Yurt Dışı Kira Sertifikaları
    precious_metals = fields.Float(data_key="km", allow_none=True)  # Kıymetli Madenler
    precious_metals_byf = fields.Float(data_key="kmbyf", allow_none=True)  # Kıymetli Madenler Cinsinden BYF
    precious_metals_kba = fields.Float(data_key="kmkba", allow_none=True)  # Kıymetli Madenler Kamu B. A.
    precious_metals_kks = fields.Float(data_key="kmkks", allow_none=True)  # Kıymetli Madenler Kamu Kira Sertifikaları
    public_domestic_debt_instruments = fields.Float(data_key="kibd", allow_none=True)  # Döviz Kamu İç Borçlanma Araçları
    private_sector_lease_certificates = fields.Float(data_key="osks", allow_none=True)  # Özel Sektör Kira Sertifikaları
    private_sector_bond = fields.Float(data_key="ost", allow_none=True)  # Özel Sektör Tahvili
    repo = fields.Float(data_key="r", allow_none=True)  # Repo
    derivatives = fields.Float(data_key="t", allow_none=True)  # Türev Araçları
    tmm = fields.Float(data_key="tpp", allow_none=True)  # Takasbank Para Piyasası
    reverse_repo = fields.Float(data_key="tr", allow_none=True)  # Ters Repo
    asset_backed_securities = fields.Float(data_key="vdm", allow_none=True)  # Varlığa Dayalı Menkul Kıymetler
    term_deposit = fields.Float(data_key="vm", allow_none=True)  # Vadeli Mevduat
    term_deposit_au = fields.Float(data_key="vmau", allow_none=True)  # Vadeli Mevduat Altın
    term_deposit_d = fields.Float(data_key="vmd", allow_none=True)  # Vadeli Mevduat Döviz
    term_deposit_tl = fields.Float(data_key="vmtl", allow_none=True)  # Vadeli Mevduat Türk Lirası
    futures_cash_collateral = fields.Float(data_key="vint", allow_none=True)  # Vadeli İşlemler Nakit Teminatları
    foreign_debt_instruments = fields.Float(data_key="yba", allow_none=True)  # Yabancı Borçlanma Aracı
    foreign_domestic_debt_instruments = fields.Float(data_key="ybkb", allow_none=True)  # Yabancı Kamu Borçlanma Araçları
    foreign_private_sector_debt_instruments = fields.Float(data_key="ybosb", allow_none=True)  # Yabancı Özel Sektör Borçlanma Araçları
    foreign_exchange_traded_funds = fields.Float(data_key="ybyf", allow_none=True)  # Yabancı Borsa Yatırım Fonları
    foreign_equity = fields.Float(data_key="yhs", allow_none=True)  # Yabancı Hisse Senedi
    foreign_securities = fields.Float(data_key="ymk", allow_none=True)  # Yabancı Menkul Kıymet
    foreign_investment_fund_participation_shares = fields.Float(data_key="yyf", allow_none=True) # Yatırım fonları katılma payları
    private_sector_international_lease_certificate = fields.Float(data_key="oksyd", allow_none=True)  # Özel Sektör Yurt Dışı Kira Sertifikaları
    private_sector_foreign_debt_instruments = fields.Float(data_key="osdb", allow_none=True)  # Özel Sektör Dış Borçlanma Araçları

    # pylint: disable=no-self-use
    # pylint: disable=unused-argument
    @pre_load
    def pre_load_hook(self, input_data, **kwargs):
        # Add the asset types without a column of their own to `other`, so that the
        # breakdown still adds up to 100.
        unnamed = sum(input_data.get(key) or 0 for key in UNNAMED_ASSET_KEYS)
        return {**input_data, "d": (input_data.get("d") or 0) + unnamed}

    @post_load
    def post_load_hook(self, output_data, **kwargs):
        # Replace None values with 0 for float fields
        output_data = {
            k: v
            if not (isinstance(self.fields[k], fields.Float) and v is None)
            else 0.0
            for k, v in output_data.items()
        }
        # Fill missing fields with default None
        output_data = {f: output_data.setdefault(f) for f in self.fields}
        return output_data

    # pylint: enable=no-self-use
    # pylint: enable=unused-argument

    class Meta:
        unknown = EXCLUDE
